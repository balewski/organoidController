"""Independent, same-side optical proportional controllers."""

import numpy as np


class SensorPController:
    """Left reflectance -> left wheel; right reflectance -> right wheel.

    Bright floor raises that wheel's speed; dark line lowers it. The base speed
    is a feedforward bias, and the proportional error is reflectance - target.
    No cross-coupling, map, pose, heading, or lap information enters this law.
    """

    def __init__(self, base_speed=6.0, gain=8.0, target=.5):
        if not np.isfinite([base_speed, gain, target]).all() or base_speed < 0 or gain < 0:
            raise ValueError("Speed and gain must be finite and nonnegative")
        if not 0 <= target <= 1:
            raise ValueError("Reflectance target must be between zero and one")
        self.base_speed, self.gain, self.target = base_speed, gain, target

    def __call__(self, observation):
        observation = np.asarray(observation)
        if observation.shape != (2,) or not np.isfinite(observation).all():
            raise ValueError("Expected two finite optical reflectance readings")
        return np.clip(self.base_speed + self.gain * (observation - self.target), 0, 14)
