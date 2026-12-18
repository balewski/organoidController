"""Motor-shaft plant view, simulation clock, oscillations, current, and delay."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class PlotDashboard(gym.Wrapper):
    def __init__(self, env, duration):
        super().__init__(env)
        self.duration = duration
        self.limit = env.unwrapped.fall_angle_deg
        self.current_limit = env.unwrapped.current_limit
        self.ramp_start = env.unwrapped.delay_ramp_start
        font = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
        self.font = ImageFont.truetype(str(font), 14) if font.exists() else ImageFont.load_default()
        self.title_font = ImageFont.truetype(str(font), 20) if font.exists() else self.font
        self.samples = []
        self.terminated = False
        self.info = {}

    def _sample(self, observation, info):
        self.samples.append([info['elapsed_time'], info['angle_deg'],
                             np.rad2deg(info['angular_velocity']), info['commanded_current'],
                             info['applied_current'], 1000 * info['response_delay']])
        self.info = info

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.samples = []
        self.terminated = False
        self._sample(observation, info)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.terminated = terminated
        self._sample(observation, info)
        return observation, reward, terminated, truncated, info

    def render(self):
        frame = self.env.render()
        height, width = frame.shape[:2]
        canvas = Image.new('RGB', (width, height + 480), (17, 23, 33))
        canvas.paste(Image.fromarray(frame), (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 14), 'MOTOR-SHAFT INVERTED PENDULUM', font=self.title_font, fill=(230, 235, 245))
        draw.text((16, 44), f'Current cap: +/-{self.current_limit:g} A  |  Fall boundary: +/-{self.limit:g} deg',
                  font=self.font, fill=(240, 165, 110))
        draw.text((16, 68), f"{self.info['delay_phase']}  |  {1000 * self.info['response_delay']:.1f} ms",
                  font=self.font, fill=(170, 210, 245))
        if self.terminated:
            label = 'UNRECOVERABLE: MAXIMUM BRAKING CANNOT CATCH' if self.info.get('unrecoverable') else 'ANGLE LIMIT CROSSED'
            draw.text((16, 92), label, font=self.font, fill=(255, 110, 90))
        elapsed = self.samples[-1][0]
        draw.rounded_rectangle((width - 180, 12, width - 12, 53), radius=7, fill=(17, 23, 33))
        draw.text((width - 166, 21), f't = {elapsed:5.2f} s', font=self.title_font, fill='white')
        data = np.asarray(self.samples)
        velocity_extent = max(30., 30 * np.ceil(np.nanmax(np.abs(data[:, 2])) / 30))
        horizon = max(self.duration, 5 * np.ceil(elapsed / 5))
        delay_extent = max(100., 50 * np.ceil(np.max(data[:, 5]) / 50))
        panels = [
            ('Shaft angle from upright [deg]', -self.limit * 1.2, self.limit * 1.2, [(1, (65, 215, 180))]),
            ('Shaft angular velocity [deg/s]', -velocity_extent, velocity_extent, [(2, (90, 170, 255))]),
            ('Motor current [A]   gold: applied   gray: command', -self.current_limit * 1.2, self.current_limit * 1.2,
             [(3, (110, 120, 140)), (4, (255, 195, 75))]),
            ('Command-response delay [ms]', 0, delay_extent, [(5, (190, 140, 255))]),
        ]
        for row, (title, low, high, series) in enumerate(panels):
            top = height + row * 120
            left, right, upper, lower = 62, width - 20, top + 33, top + 90
            draw.text((16, top + 8), title, font=self.font, fill=(225, 233, 245))
            def pixel_y(value):
                return float(np.clip(lower - (value - low) / (high - low) * (lower - upper), upper, lower))
            def pixel_x(value):
                return float(left + value / horizon * (right - left))
            for value in [low, (low + high) / 2, high]:
                y = pixel_y(value)
                draw.line((left, y, right, y), fill=(45, 57, 72))
                draw.text((8, y - 7), f'{value:g}', font=self.font, fill=(155, 170, 190))
            for t in np.linspace(0, horizon, 5):
                x = pixel_x(t)
                draw.line((x, upper, x, lower), fill=(40, 50, 65))
                draw.text((x - 7, lower + 5), f'{t:g}s', font=self.font, fill=(155, 170, 190))
            if self.env.unwrapped.delay_ramp_rate and elapsed >= self.ramp_start:
                x = pixel_x(self.ramp_start)
                draw.line((x, upper, x, lower), fill=(235, 160, 75))
            if row in (0, 2):
                cap = self.limit if row == 0 else self.current_limit
                for angle in [-cap, cap]:
                    for x in range(left, right, 12):
                        draw.line((x, pixel_y(angle), min(x + 6, right), pixel_y(angle)), fill=(225, 105, 75))
            for column, color in series:
                points = []
                for index, sample in enumerate(data):
                    if not np.isfinite(sample[column]):
                        continue
                    if column in (3, 4) and index:
                        points.append((pixel_x(data[index - 1, 0]), pixel_y(sample[column])))
                    points.append((pixel_x(sample[0]), pixel_y(sample[column])))
                if len(points) > 1:
                    draw.line(points, fill=color, width=2)
        return np.asarray(canvas)
