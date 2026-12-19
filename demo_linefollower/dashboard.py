"""Track overview, robot close-up, and live sensor/motor plots."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trajectory import draw_trajectory


class PlotDashboard(gym.Wrapper):
    def __init__(self, env, duration):
        super().__init__(env)
        self.duration = duration
        font = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
        self.font = ImageFont.truetype(str(font), 14) if font.exists() else ImageFont.load_default()
        self.title_font = ImageFont.truetype(str(font), 21) if font.exists() else self.font
        self.samples = []
        self.info = {}

    def _sample(self, observation, info):
        self.samples.append([info['elapsed_time'], *observation, *info['wheel_commands'],
                             *info['wheel_speeds'], info['cross_track_error'] * 100])
        self.info = info

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.samples = []
        self._sample(observation, info)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._sample(observation, info)
        return observation, reward, terminated, truncated, info

    def render(self):
        frame = self.env.render()
        height, width = frame.shape[:2]
        canvas = Image.new('RGB', (width, height + 360), (17, 23, 33))
        # Leave the entire track visible to the left of the trajectory.
        canvas.paste(tuple(frame[0, 0]), (0, 0, width, height))
        overview = Image.fromarray(frame).resize((520, 390), Image.Resampling.LANCZOS)
        canvas.paste(overview, (0, 130))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 12), 'TWO-SENSOR LINE FOLLOWER', font=self.title_font, fill=(20, 35, 50))
        draw.text((16, 42), 'Green: LEFT    Orange: RIGHT', font=self.font, fill=(20, 35, 50))
        draw.text((16, 65), f"Laps: {self.info['laps']:.2f} / {self.env.unwrapped.target_laps:g}",
                  font=self.font, fill=(20, 35, 50))
        data = np.asarray(self.samples)
        reflectance = data[:, 2] - data[:, 1]
        speed = data[:, 6] - data[:, 5]
        panel_x = width - 275
        draw.rounded_rectangle((panel_x, 12, width - 12, 133), radius=7, fill=(17, 23, 33))
        draw.text((panel_x + 16, 21), f"t = {self.info['elapsed_time']:5.2f} s", font=self.title_font, fill='white')
        for index, label in enumerate([
                f"Reflectance R-L: {reflectance[-1]:+.3f}",
                f"Wheel speed R-L: {speed[-1]:+.2f} rad/s",
                f"Tracking error: {data[-1, 7]:+.2f} cm"]):
            draw.text((panel_x + 16, 55 + index * 23), label, font=self.font, fill=(225, 233, 245))
        draw_trajectory(draw, self.font, self.title_font, (panel_x, 148),
                        data[:, 0], reflectance, speed,
                        x_label='Reflectance R-L', y_label='Wheel speed R-L [rad/s]',
                        x_limit=1., y_limit=max(6, np.ceil(np.nanmax(np.abs(speed)))))
        # Keep the inset in the empty middle so all alternating turns stay visible.
        inset = Image.fromarray(self.env.unwrapped.closeup()).resize((156, 156), Image.Resampling.LANCZOS)
        inset_x, inset_y = (overview.width - inset.width) // 2, 130 + (overview.height - inset.height) // 2
        canvas.paste(inset, (inset_x, inset_y))
        draw.rectangle((inset_x, inset_y, inset_x + inset.width, inset_y + inset.height),
                       outline=(65, 75, 90), width=2)
        green, orange = (65, 215, 145), (255, 165, 65)
        panels = [
            ('Optical reflectance: 0 = black, 1 = white', 0., 1., [(1, green), (2, orange)]),
            ('Wheel speed [rad/s]   solid: measured   faint: command', 0., 14.,
             [(3, (40, 90, 65)), (4, (100, 65, 35)), (5, green), (6, orange)]),
            ('Tracking error [cm] (measurement only, not controller input)', -5., 5., [(7, (100, 170, 255))]),
        ]
        # Keep a fixed one-lap scale and scroll only on longer recordings.
        end = max(self.duration, data[-1, 0])
        start = end - self.duration
        visible = data[data[:, 0] >= start - 1e-9]
        tick_step = max(1, int(np.ceil(self.duration / 8)))
        first_tick = int(np.ceil(start / tick_step)) * tick_step
        ticks = list(range(first_tick, int(end) + 1, tick_step))
        if ticks and int(end) - ticks[-1] >= tick_step / 2:
            ticks.append(int(end))
        for row, (title, low, high, series) in enumerate(panels):
            top = height + row * 120
            left, right, upper, lower = 55, width - 20, top + 33, top + 90
            draw.text((15, top + 8), title, font=self.font, fill=(225, 233, 245))
            for value in (low, (low + high) / 2, high):
                y = lower - (value - low) / (high - low) * (lower - upper)
                draw.line((left, y, right, y), fill=(45, 57, 72))
                draw.text((8, y - 7), f'{value:g}', font=self.font, fill=(155, 170, 190))
            for t in ticks:
                x = left + (t - start) / self.duration * (right - left)
                draw.line((x, upper, x, lower), fill=(40, 50, 65))
                draw.text((x, lower + 5), f'{t}s', anchor='mt', font=self.font, fill=(155, 170, 190))
            for column, color in series:
                points = [(float(left + (sample[0] - start) / self.duration * (right - left)),
                           float(np.clip(lower - (sample[column] - low) / (high - low) * (lower - upper), upper, lower)))
                          for sample in visible]
                if len(points) > 1:
                    draw.line(points, fill=color, width=2)
        return np.asarray(canvas)
