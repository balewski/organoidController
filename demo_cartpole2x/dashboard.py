"""Compose the MuJoCo view, simulation clock, and experiment time series."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from env_wrapper import absolute_angles
from trajectory import draw_trajectory


class PlotDashboard(gym.Wrapper):
    """Render both links above four synchronized plots; preserve Gym's API."""

    def __init__(self, env, duration, disturbance_time=None):
        super().__init__(env)
        self.duration = duration
        self.limit = env.get_wrapper_attr("fall_angle_deg")
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        self.font = ImageFont.truetype(str(font_path), 14) if font_path.exists() else ImageFont.load_default()
        self.large_font = ImageFont.truetype(str(font_path), 22) if font_path.exists() else self.font
        self.samples = []
        self.terminated = False
        self.disturbance_time = disturbance_time
        self.first_fall_time = None
        self.phase = "BALANCING"

    def _sample(self, observation, elapsed, force):
        angles = np.rad2deg(absolute_angles(observation))
        # The upper hinge rate is relative to the moving lower link.
        rates = np.rad2deg([observation[4], observation[4] + observation[5]])
        self.samples.append((elapsed, float(observation[0]), *angles, force, *rates))

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.samples = []
        self._sample(observation, 0.0, 0.0)
        self.terminated = False
        self.first_fall_time = None
        self.phase = "BALANCING"
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._sample(observation, info["elapsed_time"], info["applied_force"])
        self.terminated = terminated
        self.first_fall_time = info["first_fall_time"]
        self.phase = info["phase"]
        return observation, reward, terminated, truncated, info

    def render(self):
        frame = self.env.render()
        plant = Image.fromarray(frame).resize((680, 544), Image.Resampling.LANCZOS)
        width, height = 880, 376 + plant.height
        canvas = Image.new("RGB", (width, height + 480), (17, 23, 33))
        canvas.paste("black", (0, 0, width, height))
        canvas.paste(plant, ((width - plant.width) // 2, 376))
        draw = ImageDraw.Draw(canvas)
        elapsed = self.samples[-1][0]
        draw.rounded_rectangle((564, 12, width - 12, 364), radius=7, fill=(17, 23, 33))
        draw.text((580, 24), "DOUBLE CART-POLE", font=self.large_font, fill=(225, 233, 245))
        draw.text((580, 60), f"t = {elapsed:6.2f} s", font=self.large_font, fill="white")
        _, _, lower_angle, upper_angle, applied_force, lower_rate, upper_rate = self.samples[-1]
        for index, label in enumerate([
                f"Lower angle: {lower_angle:+.2f} deg",
                f"Upper angle: {upper_angle:+.2f} deg",
                f"Lower velocity: {lower_rate:+.1f} deg/s",
                f"Upper velocity: {upper_rate:+.1f} deg/s",
                f"Applied force: {applied_force:+.2f} N"]):
            draw.text((580, 100 + index * 23), label, font=self.font, fill=(225, 233, 245))
        draw.text((580, 228), f"Each link limit: +/-{self.limit:g} deg to vertical", font=self.font, fill=(255, 155, 110))
        draw.text((580, 277), self.phase, font=self.font,
                  fill=(255, 110, 90) if self.first_fall_time is not None else (160, 220, 170))
        if self.first_fall_time is not None:
            draw.text((580, 305), f"After fall: {elapsed - self.first_fall_time:.2f} s",
                      font=self.font, fill=(255, 110, 90))

        data = np.asarray(self.samples)
        force_extent = max(5.0, 5 * np.ceil(np.nanmax(np.abs(data[:, 4])) / 5))
        angle_peak = np.nanmax(np.abs(data[:, 2:4]))
        angle_extent = max(18, self.limit * 1.2, 15 * np.ceil(angle_peak / 15))
        plot_angle = max(5, 5 * np.ceil(angle_peak / 5))
        phase_speed = max(10, 10 * np.ceil(np.nanmax(np.abs(data[:, 5:7])) / 10))
        draw_trajectory(draw, self.font, self.large_font, (12, 12),
                        data[:, 0], data[:, 2], data[:, 5], second_x=data[:, 3], second_y=data[:, 6],
                        title="Phase space", x_label="Angle to vertical [deg]",
                        y_label="Angular velocity [deg/s]", x_limit=plot_angle, y_limit=phase_speed)
        draw_trajectory(draw, self.font, self.large_font, (288, 12),
                        data[:, 0], data[:, 2], data[:, 4], second_x=data[:, 3],
                        x_label="Angle to vertical [deg]", y_label="Applied cart force [N]",
                        x_limit=plot_angle, y_limit=force_extent)
        horizon = max(self.duration, np.ceil(elapsed))
        plots = [
            ("Cart displacement [m]", 1, 1.1, (80, 160, 255)),
            ("Lower pole angle to vertical [deg]", 2, angle_extent, (70, 220, 190)),
            ("Upper pole angle to vertical [deg]", 3, angle_extent, (175, 135, 255)),
            ("Applied cart force [N]", 4, force_extent, (255, 195, 75)),
        ]
        for row, (title, column, extent, color) in enumerate(plots):
            top = height + row * 120
            left, right, upper, lower = 70, width - 24, top + 32, top + 90
            draw.text((18, top + 7), title, font=self.font, fill=(225, 233, 245))
            draw.text((width - 150, top + 7), f"{data[-1, column]:+.3f}", font=self.font, fill=color)

            def pixel_y(value):
                return float(np.clip(lower - (value + extent) / (2 * extent) * (lower - upper), upper, lower))

            def pixel_x(value):
                return float(left + value / horizon * (right - left))

            for value in [-extent, 0, extent]:
                y = pixel_y(value)
                draw.line((left, y, right, y), fill=(50, 61, 77))
                draw.text((8, y - 8), f"{value:g}", font=self.font, fill=(155, 170, 190))
            for t in np.linspace(0, horizon, 5):
                x = pixel_x(t)
                draw.line((x, upper, x, lower), fill=(40, 50, 65))
                draw.text((x - 8, lower + 5), f"{t:g}s", font=self.font, fill=(155, 170, 190))
            for event_time, event_color in ((self.disturbance_time, (245, 185, 65)),
                                            (self.first_fall_time, (245, 95, 80))):
                if event_time is not None and event_time <= elapsed:
                    x = pixel_x(event_time)
                    draw.line((x, upper, x, lower), fill=event_color)
            if column in (2, 3):
                for angle in [-self.limit, self.limit]:
                    y = pixel_y(angle)
                    for x in range(left, right, 12):
                        draw.line((x, y, min(x + 6, right), y), fill=(230, 105, 75))
            points = []
            for i, sample in enumerate(data):
                if not np.isfinite(sample[column]):
                    continue
                y = pixel_y(sample[column])
                if column == 4 and i:
                    # Force is held over the preceding control interval.
                    points.append((pixel_x(data[i - 1, 0]), y))
                points.append((pixel_x(sample[0]), y))
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            if points:
                x, y = points[-1]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        return np.asarray(canvas)
