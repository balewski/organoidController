"""Upright PD stabilization using motor-shaft angle and angular velocity."""

import numpy as np


class MotorPDController:
    def __init__(self, action_space, kp=4.0, kd=.6):
        if not np.isfinite([kp, kd]).all() or kp < 0 or kd < 0:
            raise ValueError('PD gains must be finite and nonnegative')
        self.action_space, self.kp, self.kd = action_space, kp, kd

    def __call__(self, observation):
        observation = np.asarray(observation)
        if observation.shape != (2,) or not np.isfinite(observation).all():
            raise ValueError('Expected finite [shaft_angle, shaft_velocity]')
        angle, angular_velocity = observation
        torque = -self.kp * angle - self.kd * angular_velocity
        return np.clip(np.array([torque]), self.action_space.low, self.action_space.high)
