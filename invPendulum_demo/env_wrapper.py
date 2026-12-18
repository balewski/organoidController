"""A fixed motor directly drives the shaft-mounted inverted pendulum."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


DEFAULT_XML = Path(__file__).resolve().with_name('pendulum.xml')


class MotorPendulumEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}

    def __init__(self, xml_file=DEFAULT_XML, *, frame_skip=25, max_steps=400,
                 initial_angle_deg=8., reset_noise=.005, terminal_reward_only=True,
                 render_mode='rgb_array'):
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if not np.isfinite([initial_angle_deg, reset_noise]).all() or reset_noise < 0:
            raise ValueError('Initial angle and noise must be finite; noise must be nonnegative')
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Supported render modes are None and rgb_array')
        self.model = mujoco.MjModel.from_xml_path(str(Path(xml_file).expanduser().resolve(strict=True)))
        if (self.model.nq, self.model.nv, self.model.nu) != (1, 1, 1):
            raise ValueError('Expected exactly one motor-shaft hinge and one actuator')
        self.data = mujoco.MjData(self.model)
        self.frame_skip, self.max_steps = frame_skip, max_steps
        self.dt = float(frame_skip * self.model.opt.timestep)
        self.metadata = {**type(self).metadata, 'render_fps': max(1, round(1 / self.dt))}
        self.initial_angle = float(np.deg2rad(initial_angle_deg))
        self.reset_noise = reset_noise
        self.terminal_reward_only = terminal_reward_only
        self.fall_angle_deg = float(self.model.numeric('fall_angle_deg').data[0])
        if not np.isfinite(self.fall_angle_deg) or not 0 < self.fall_angle_deg < 90:
            raise ValueError('XML fall_angle_deg must be between 0 and 90')
        self.fall_angle = np.deg2rad(self.fall_angle_deg)
        if abs(self.initial_angle) + reset_noise >= self.fall_angle:
            raise ValueError('Initial angle plus reset noise must lie inside the upright limits')
        pivot = self.model.body('pendulum').pos
        for name, sign in [('limit_minus', -1), ('limit_plus', 1)]:
            site = self.model.site(name)
            angle = sign * self.fall_angle
            site.pos[:] = pivot + site.size[1] * np.array([np.sin(angle), 0, np.cos(angle)])
            site.quat[:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        limits = self.model.actuator_ctrlrange[0]
        self.action_space = gym.spaces.Box(np.array([limits[0]]), np.array([limits[1]]), dtype=np.float64)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float64)
        self.render_mode, self.renderer = render_mode, None
        self.steps = self.upright_steps = 0

    def _observation(self):
        return np.array([self.data.sensor('encoder_angle').data[0],
                         self.data.sensor('encoder_velocity').data[0]], dtype=np.float64)

    def _info(self):
        return {'elapsed_time': self.steps * self.dt,
                'upright_time': self.upright_steps * self.dt,
                'angle_deg': float(np.rad2deg(self.data.qpos[0])),
                'angular_velocity': float(self.data.qvel[0]),
                'commanded_torque': float(self.data.ctrl[0]),
                'applied_torque': float(self.data.sensor('applied_motor_torque').data[0]),
                'shaft_speed': float(self.data.qvel[0])}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self.initial_angle + self.np_random.uniform(-self.reset_noise, self.reset_noise)
        self.data.qvel[0] = self.np_random.uniform(-self.reset_noise, self.reset_noise)
        self.steps = self.upright_steps = 0
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Action must be a one-element finite torque command')
        self.data.ctrl[:] = np.clip(action, self.action_space.low, self.action_space.high)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        # Refresh encoder outputs at the final state, after the integration step.
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        observation = self._observation()
        finite = np.isfinite(observation).all()
        terminated = bool(not finite or abs(observation[0]) > self.fall_angle)
        if not terminated:
            self.upright_steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        info = self._info()
        terminal_reward = info['upright_time'] if terminated else 0.
        reward = terminal_reward if self.terminal_reward_only else float(not terminated)
        info.update(terminal_reward=terminal_reward,
                    reason='nonfinite state' if not finite else 'angle limit crossed' if terminated else
                    'time limit (balanced)' if truncated else 'balancing')
        return observation, float(reward), terminated, bool(truncated), info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=600, width=800)
        self.renderer.update_scene(self.data, camera='overview')
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
