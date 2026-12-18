"""Track overview, robot close-up, and live sensor/motor plots."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont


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
        canvas.paste(Image.fromarray(frame), (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 12), 'TWO-SENSOR LINE FOLLOWER', font=self.title_font, fill=(20, 35, 50))
        draw.text((16, 42), 'Green: LEFT    Orange: RIGHT', font=self.font, fill=(20, 35, 50))
        draw.text((16, 65), f"Laps: {self.info['laps']:.2f} / {self.env.unwrapped.target_laps:g}",
                  font=self.font, fill=(20, 35, 50))
        draw.rounded_rectangle((width - 180, 12, width - 12, 53), radius=7, fill=(17, 23, 33))
        draw.text((width - 166, 21), f"t = {self.info['elapsed_time']:5.2f} s", font=self.title_font, fill='white')
        # Keep the inset in the empty middle so all alternating turns stay visible.
        inset_x, inset_y = (width - 220) // 2, (height - 220) // 2
        canvas.paste(Image.fromarray(self.env.unwrapped.closeup()), (inset_x, inset_y))
        draw.rectangle((inset_x, inset_y, inset_x + 220, inset_y + 220), outline=(65, 75, 90), width=2)
        draw.rectangle((inset_x + 2, inset_y + 2, inset_x + 218, inset_y + 24), fill=(245, 245, 242))
        draw.text((inset_x + 10, inset_y + 5), 'Optical sensors / wheels', font=self.font, fill=(20, 35, 50))
        data = np.asarray(self.samples)
        green, orange = (65, 215, 145), (255, 165, 65)
        panels = [
            ('Optical reflectance: 0 = black, 1 = white', 0., 1., [(1, green), (2, orange)]),
            ('Wheel speed [rad/s]   solid: measured   faint: command', 0., 14.,
             [(3, (40, 90, 65)), (4, (100, 65, 35)), (5, green), (6, orange)]),
            ('Tracking error [cm] (measurement only, not controller input)', -5., 5., [(7, (100, 170, 255))]),
        ]
        for row, (title, low, high, series) in enumerate(panels):
            top = height + row * 120
            left, right, upper, lower = 55, width - 20, top + 33, top + 90
            draw.text((15, top + 8), title, font=self.font, fill=(225, 233, 245))
            for value in (low, (low + high) / 2, high):
                y = lower - (value - low) / (high - low) * (lower - upper)
                draw.line((left, y, right, y), fill=(45, 57, 72))
                draw.text((8, y - 7), f'{value:g}', font=self.font, fill=(155, 170, 190))
            for t in np.linspace(0, self.duration, 5):
                x = left + t / self.duration * (right - left)
                draw.line((x, upper, x, lower), fill=(40, 50, 65))
                draw.text((x - 7, lower + 5), f'{t:g}s', font=self.font, fill=(155, 170, 190))
            for column, color in series:
                points = [(float(left + sample[0] / self.duration * (right - left)),
                           float(np.clip(lower - (sample[column] - low) / (high - low) * (lower - upper), upper, lower)))
                          for sample in data]
                if len(points) > 1:
                    draw.line(points, fill=color, width=2)
        return np.asarray(canvas)
