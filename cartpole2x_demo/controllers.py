"""Discrete LQR balance control derived from the loaded MuJoCo plant."""

import mujoco
import numpy as np


class BalanceController:
    """Linear feedback around upright, with the cart as the only actuator.

    Linearize a separate model at the actual control interval. Ignore dry
    friction only in this local linear model; the simulation retains all
    friction, saturation, and rail limits. Solve the discrete Riccati equation
    using NumPy so no new container dependencies are needed.
    """

    def __init__(self, env):
        model = mujoco.MjModel.from_xml_path(env.unwrapped.fullpath)
        model.dof_frictionloss[:] = 0
        data = mujoco.MjData(model)
        frame_skip = env.unwrapped.frame_skip

        def transition(state, force):
            mujoco.mj_resetData(model, data)
            data.qpos[:] = state[:3]
            data.qvel[:] = state[3:]
            data.ctrl[0] = force
            mujoco.mj_step(model, data, nstep=frame_skip)
            return np.concatenate([data.qpos, data.qvel]).copy()

        epsilon = 1e-5
        basis = np.eye(6) * epsilon
        a = np.column_stack([(transition(dx, 0) - transition(-dx, 0)) / (2 * epsilon)
                             for dx in basis])
        b = ((transition(np.zeros(6), epsilon) - transition(np.zeros(6), -epsilon))
             / (2 * epsilon))[:, None]
        q = np.diag([20., 500., 500., 10., 20., 20.])
        r = np.array([[.1]])
        p = q.copy()
        for _ in range(20000):
            gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
            updated = q + a.T @ p @ (a - b @ gain)
            if np.max(np.abs(updated - p)) < 1e-8:
                break
            p = updated
        else:
            raise ValueError("Balance controller did not converge for this plant/timestep")
        if np.max(np.abs(np.linalg.eigvals(a - b @ gain))) >= 1:
            raise ValueError("The linearized balance controller is not stable")
        self.gain = gain
        self.action_space = env.action_space

    def __call__(self, observation):
        return np.clip(-self.gain @ observation,
                       self.action_space.low, self.action_space.high)


class ScheduledFallController:
    """Balance, then use a finite cart-force pulse followed by zero force."""

    def __init__(self, controller, action_space, fall_at=5.0, push_duration=.3, fall_force=100.):
        self.controller = controller
        self.action_space = action_space
        self.fall_at = fall_at
        self.push_duration = push_duration
        self.fall_force = fall_force

    def __call__(self, observation, elapsed):
        if self.fall_at is None or elapsed < self.fall_at - 1e-9:
            return self.controller(observation), "BALANCING"
        if elapsed < self.fall_at + self.push_duration - 1e-9:
            action = np.clip(np.array([self.fall_force]), self.action_space.low, self.action_space.high)
            return action, "CART PUSH / CONTROL OFF"
        return np.zeros(1, dtype=self.action_space.dtype), "FALLING / CONTROL OFF"
