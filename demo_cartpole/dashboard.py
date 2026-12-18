"""Cart-pole view, noisy inputs, cart motion, applied force, and delay."""

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class PlotDashboard(gym.Wrapper):
    def __init__(self, env, duration):
        super().__init__(env)
        self.duration = duration
        self.limit = env.get_wrapper_attr('guide_angle_deg')
        self.stop_limit = env.get_wrapper_attr('fall_angle_deg')
        self.force_limit = env.get_wrapper_attr('force_limit')
        self.track_min, self.track_max = env.get_wrapper_attr('track_min'), env.get_wrapper_attr('track_max')
        self.events = sorted(set([env.get_wrapper_attr('noise_start')] + list(env.get_wrapper_attr('delay_schedule')[1:, 0])))
        font = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
        self.font = ImageFont.truetype(str(font), 14) if font.exists() else ImageFont.load_default()
        self.title_font = ImageFont.truetype(str(font), 20) if font.exists() else self.font
        self.samples = []
        self.terminated = False
        self.info = {}

    def _sample(self, observation, info):
        self.samples.append([info['elapsed_time'], info['angle_deg'],
                             np.rad2deg(info['angular_velocity']), info['commanded_force'],
                             info['applied_force'], 1000 * info['response_delay'],
                             info['input_angle_deg'], info['input_velocity_deg_s'], info['cart_position']])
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
        canvas = Image.new('RGB', (width, height + 600), (17, 23, 33))
        canvas.paste(Image.fromarray(frame), (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 14), 'TALL CART-POLE', font=self.title_font, fill=(230, 235, 245))
        draw.text((16, 44), f'Force cap: +/-{self.force_limit:g} N  |  Guides: +/-{self.limit:g} deg',
                  font=self.font, fill=(240, 165, 110))
        draw.text((16, 68), f"Delay: {1000 * self.info['response_delay']:.0f} ms  |  Angle noise: +/-{self.info['noise_amplitude_deg']:g} deg",
                  font=self.font, fill=(170, 210, 245))
        if self.terminated:
            label = f'STOP: TRUE ANGLE EXCEEDED +/-{self.stop_limit:g} DEG'
            draw.text((16, 92), label, font=self.font, fill=(255, 110, 90))
        elif self.info.get('control_lost'):
            draw.text((16, 92), f"CONTROL LOST AT {self.info['control_loss_time']:.3f} s; TRACING FALL",
                      font=self.font, fill=(255, 170, 90))
        elapsed = self.samples[-1][0]
        draw.rounded_rectangle((width - 275, 12, width - 12, 179), radius=7, fill=(17, 23, 33))
        draw.text((width - 259, 21), f't = {elapsed:6.3f} s', font=self.title_font, fill='white')
        for index, label in enumerate([
                f"Input angle: {self.info['input_angle_deg']:+.2f} deg",
                f"Derived velocity: {self.info['input_velocity_deg_s']:+.1f} deg/s",
                f"Applied force: {self.info['applied_force']:+.2f} N",
                f"Cart position: {self.info['cart_position']:+.3f} m",
                f"Rail-end margin: {self.info['rail_margin']:.2f} m"]):
            draw.text((width - 259, 55 + index * 23), label, font=self.font, fill=(225, 233, 245))
        data = np.asarray(self.samples)
        velocity_extent = max(30., 30 * np.ceil(np.nanmax(np.abs(data[:, [2, 7]])) / 30))
        # Duration is fixed before recording; only the visible trace grows.
        horizon = self.duration
        angle_peak = float(np.nanmax(np.abs(data[:, [1, 6]])))
        angle_extent = 16. if angle_peak <= 16. else float(np.ceil(1.15 * angle_peak))
        delay_extent = max(100., 50 * np.ceil(np.max(data[:, 5]) / 50))
        panels = [
            ('Angle [deg]   green: true   gray: input   dashed: +/-15 deg', -angle_extent, angle_extent,
             [(6, (110, 120, 140)), (1, (65, 215, 180))]),
            (f'Velocity [deg/s]   blue: true   gray: {self.env.get_wrapper_attr("velocity_estimator")} ({self.env.get_wrapper_attr("angle_window")} angles)', -velocity_extent, velocity_extent,
             [(7, (110, 120, 140)), (2, (90, 170, 255))]),
            ('Cart force [N]   gold: applied   gray: command', -self.force_limit * 1.2, self.force_limit * 1.2,
             [(3, (110, 120, 140)), (4, (255, 195, 75))]),
            ('Command-response delay [ms]', 0, delay_extent, [(5, (190, 140, 255))]),
            (f'Cart displacement [m]   dashed: {self.track_min:g} / {self.track_max:g} m rail limits',
             self.track_min-0.05*(self.track_max-self.track_min),
             self.track_max+0.05*(self.track_max-self.track_min), [(8, (90, 170, 255))]),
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
                draw.text((8, y - 7), f'{value:.3g}', font=self.font, fill=(155, 170, 190))
            tick_step = max(1, int(np.ceil(horizon / 4)))
            time_ticks = list(range(0, int(np.floor(horizon)) + 1, tick_step))
            last_second = int(np.floor(horizon))
            if last_second - time_ticks[-1] >= max(1, tick_step / 2):
                time_ticks.append(last_second)
            for t in time_ticks:
                x = pixel_x(t)
                draw.line((x, upper, x, lower), fill=(40, 50, 65))
                label = f'{t:d}s'
                label_width = draw.textlength(label, font=self.font)
                label_x = max(0, min(x - label_width / 2, width - label_width - 4))
                draw.text((label_x, lower + 5), label, font=self.font, fill=(155, 170, 190))
            for event in self.events:
                if elapsed >= event and event <= horizon:
                    x = pixel_x(event)
                    draw.line((x, upper, x, lower), fill=(235, 160, 75))
            if row in (0, 2, 4):
                cap = self.limit if row == 0 else self.force_limit
                references = [self.track_min,self.track_max] if row == 4 else [-cap,cap]
                for angle in references:
                    if not low <= angle <= high:
                        continue
                    for x in range(left, right, 12):
                        draw.line((x, pixel_y(angle), min(x + 6, right), pixel_y(angle)), fill=(225, 105, 75))
            for column, color in series:
                points = []
                for index, sample in enumerate(data):
                    if not np.isfinite(sample[column]):
                        continue
                    if column in (3, 4) and index:
                        points.append((pixel_x(data[index - 1, 0]), pixel_y(sample[column])))
                    if column == 5 and index:
                        points.append((pixel_x(sample[0]), pixel_y(data[index - 1, column])))
                    points.append((pixel_x(sample[0]), pixel_y(sample[column])))
                if len(points) > 1:
                    draw.line(points, fill=color, width=2)
        return np.asarray(canvas)
