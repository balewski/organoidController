"""Causal pole-angle sensing, matching the inverted-pendulum experiment."""

from collections import deque
import numpy as np


class AngleSensor:
    def __init__(self, dt, noise_deg=2., noise_start=3., window=5, estimator='quadratic'):
        if not np.isfinite([dt, noise_deg, noise_start]).all() or dt <= 0 or min(noise_deg, noise_start) < 0:
            raise ValueError('Sensor timing/noise must be finite and nonnegative; dt must be positive')
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError('Angle window must be a positive integer')
        if estimator not in ('quadratic', 'angle_mean') or (estimator == 'quadratic' and window < 3):
            raise ValueError('Use quadratic with >=3 angles, or angle_mean with >=1')
        self.dt, self.noise_deg, self.noise_start = dt, noise_deg, noise_start
        self.window, self.estimator = window, estimator
        self.clear()

    def clear(self):
        self.angles, self.times = deque(maxlen=self.window), deque(maxlen=self.window)
        self.measured = self.velocity = self.raw_velocity = self.filtered = self.noise = 0.

    def sample(self, true_angle, time, rng):
        amplitude = self.noise_deg if time >= self.noise_start else 0.
        self.noise = float(np.deg2rad(rng.uniform(-amplitude, amplitude))) if amplitude else 0.
        measured = float(true_angle) + self.noise
        interval = time - self.times[-1] if self.times else None
        self.raw_velocity = 0. if interval is None else (measured - self.measured) / interval
        previous_filtered = self.filtered
        self.angles.append(measured)
        self.times.append(time)
        if self.estimator == 'quadratic' and len(self.angles) > 1:
            x = (np.asarray(self.times) - time) / self.dt
            coefficients = np.linalg.lstsq(np.vander(x, N=min(3, len(x)), increasing=True),
                                           np.asarray(self.angles), rcond=None)[0]
            self.filtered = float(coefficients[0])
            self.velocity = float(coefficients[1] / self.dt)
        else:
            self.filtered = float(np.mean(self.angles))
            self.velocity = 0. if interval is None else (self.filtered - previous_filtered) / interval
        self.measured = measured
        return measured, self.velocity
