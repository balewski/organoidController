"""Compose the MuJoCo view, simulation clock, and experiment time series."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class PlotDashboard(gym.Wrapper):
    """Render the plant above three synchronized plots; preserve Gym's API."""

    def __init__(self, env, duration):
        super().__init__(env)
        self.duration = duration
        self.limit = env.get_wrapper_attr("fall_angle_deg")
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        self.font = ImageFont.truetype(str(font_path), 14) if font_path.exists() else ImageFont.load_default()
        self.large_font = ImageFont.truetype(str(font_path), 22) if font_path.exists() else self.font
        self.samples = []
        self.terminated = False

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.samples = [(0.0, float(observation[0]), float(np.rad2deg(observation[1])), 0.0)]
        self.terminated = False
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.samples.append((info["elapsed_time"], float(observation[0]),
                             float(np.rad2deg(observation[1])), info["applied_force"]))
        self.terminated = terminated
        return observation, reward, terminated, truncated, info

    def render(self):
        frame = self.env.render()
        height, width = frame.shape[:2]
        canvas = Image.new("RGB", (width, height + 360), (17, 23, 33))
        canvas.paste(Image.fromarray(frame), (0, 0))
        draw = ImageDraw.Draw(canvas)
        elapsed = self.samples[-1][0]
        draw.rounded_rectangle((width - 190, 14, width - 14, 60), radius=8, fill=(17, 23, 33))
        draw.text((width - 176, 24), f"t = {elapsed:6.2f} s", font=self.large_font, fill="white")
        draw.text((18, 18), "TALL CART-POLE", font=self.large_font, fill=(225, 233, 245))
        draw.text((18, 48), f"Orange guides: +/-{self.limit:g} deg", font=self.font, fill=(255, 155, 110))
        if self.terminated:
            draw.text((18, 72), "ANGLE LIMIT CROSSED", font=self.font, fill=(255, 110, 90))

        data = np.asarray(self.samples)
        force_extent = max(5.0, 5 * np.ceil(np.nanmax(np.abs(data[:, 3])) / 5))
        plots = [
            ("Cart displacement [m]", 1, 1.1, (80, 160, 255)),
            ("Pole displacement [deg]", 2, max(18, self.limit * 1.2), (70, 220, 190)),
            ("Applied cart force [N]", 3, force_extent, (255, 195, 75)),
        ]
        for row, (title, column, extent, color) in enumerate(plots):
            top = height + row * 120
            left, right, upper, lower = 70, width - 24, top + 32, top + 90
            draw.text((18, top + 7), title, font=self.font, fill=(225, 233, 245))
            draw.text((width - 150, top + 7), f"{data[-1, column]:+.3f}", font=self.font, fill=color)

            def pixel_y(value):
                return float(np.clip(lower - (value + extent) / (2 * extent) * (lower - upper), upper, lower))

            def pixel_x(value):
                return float(left + value / self.duration * (right - left))

            for value in [-extent, 0, extent]:
                y = pixel_y(value)
                draw.line((left, y, right, y), fill=(50, 61, 77))
                draw.text((8, y - 8), f"{value:g}", font=self.font, fill=(155, 170, 190))
            for t in np.linspace(0, self.duration, 5):
                x = pixel_x(t)
                draw.line((x, upper, x, lower), fill=(40, 50, 65))
                draw.text((x - 8, lower + 5), f"{t:g}s", font=self.font, fill=(155, 170, 190))
            if column == 2:
                for angle in [-self.limit, self.limit]:
                    y = pixel_y(angle)
                    for x in range(left, right, 12):
                        draw.line((x, y, min(x + 6, right), y), fill=(230, 105, 75))
            points = []
            for i, sample in enumerate(data):
                if not np.isfinite(sample[column]):
                    continue
                y = pixel_y(sample[column])
                if column == 3 and i:
                    # Force is held over the preceding control interval.
                    points.append((pixel_x(data[i - 1, 0]), y))
                points.append((pixel_x(sample[0]), y))
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            if points:
                x, y = points[-1]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        return np.asarray(canvas)
