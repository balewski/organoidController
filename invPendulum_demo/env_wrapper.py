"""A fixed motor directly drives the shaft-mounted inverted pendulum."""

from pathlib import Path
from bisect import bisect_right

import gymnasium as gym
import mujoco
import numpy as np


DEFAULT_XML = Path(__file__).resolve().with_name('pendulum.xml')


class MotorPendulumEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}

    def __init__(self, xml_file=DEFAULT_XML, *, frame_skip=25, max_steps=400,
                 initial_angle_deg=8., reset_noise=.005, terminal_reward_only=True,
                 render_mode='rgb_array', response_delay=0., delay_ramp_start=10.,
                 delay_ramp_rate=0., current_limit=None, torque_constant=None,
                 require_unrecoverable=False):
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if not np.isfinite([initial_angle_deg, reset_noise]).all() or reset_noise < 0:
            raise ValueError('Initial angle and noise must be finite; noise must be nonnegative')
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Supported render modes are None and rgb_array')
        if (not np.isfinite([response_delay, delay_ramp_start, delay_ramp_rate]).all()
                or min(response_delay, delay_ramp_start, delay_ramp_rate) < 0 or delay_ramp_rate >= 1):
            raise ValueError('Delay/start must be nonnegative; ramp rate must be in [0, 1) s/s')
        self.model = mujoco.MjModel.from_xml_path(str(Path(xml_file).expanduser().resolve(strict=True)))
        if (self.model.nq, self.model.nv, self.model.nu) != (1, 1, 1):
            raise ValueError('Expected exactly one motor-shaft hinge and one actuator')
        if not np.allclose(self.model.actuator_gear[0], [1, 0, 0, 0, 0, 0]):
            raise ValueError('Current conversion requires direct drive with gear=1')
        self.torque_constant = float(self.model.numeric('torque_constant').data[0]
                                     if torque_constant is None else torque_constant)
        self.current_limit = float(self.model.numeric('current_limit').data[0]
                                   if current_limit is None else current_limit)
        if not np.isfinite([self.torque_constant, self.current_limit]).all() or min(self.torque_constant, self.current_limit) <= 0:
            raise ValueError('Torque constant and current limit must be finite and positive')
        self.torque_limit = self.torque_constant * self.current_limit
        self.model.actuator_ctrlrange[0] = [-self.torque_limit, self.torque_limit]
        self.model.actuator_forcerange[0] = [-self.torque_limit, self.torque_limit]
        self.model.actuator_ctrllimited[0] = self.model.actuator_forcelimited[0] = True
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
        self.response_delay, self.delay_ramp_start, self.delay_ramp_rate = response_delay, delay_ramp_start, delay_ramp_rate
        self.require_unrecoverable = require_unrecoverable
        self.command_times, self.command_history = [], []
        self.requested_torque = self.peak_current = self.mean_current = 0.
        self.first_crossing_time = None

    def delay_at(self, time):
        return self.response_delay + self.delay_ramp_rate * max(0., time - self.delay_ramp_start)

    def braking_probe(self):
        """Can ideal immediate full opposing torque catch this outward fall?

        Simulate a separate data object with identical state and no command delay.
        Reaching horizontal before outward velocity reverses proves loss of the
        upright catch under the current cap. It does not rule out later swing-up.
        """
        angle, speed = float(self.data.qpos[0]), float(self.data.qvel[0])
        direction = np.sign(angle)
        if direction * speed <= 0:
            return {'unrecoverable': False, 'braking_result': 'already returning', 'braking_time': 0.}
        probe = mujoco.MjData(self.model)
        probe.qpos[:] = self.data.qpos
        probe.qvel[:] = self.data.qvel
        probe.ctrl[0] = -direction * self.torque_limit
        mujoco.mj_forward(self.model, probe)
        for _ in range(round(3 / self.model.opt.timestep)):
            if abs(probe.qpos[0]) >= np.pi / 2:
                return {'unrecoverable': True, 'braking_result': 'horizontal reached despite maximum braking',
                        'braking_time': float(probe.time)}
            if direction * probe.qvel[0] <= 0:
                return {'unrecoverable': False, 'braking_result': 'outward motion stopped',
                        'braking_time': float(probe.time)}
            mujoco.mj_step(self.model, probe)
        return {'unrecoverable': False, 'braking_result': 'probe inconclusive', 'braking_time': float(probe.time)}

    def _observation(self):
        return np.array([self.data.sensor('encoder_angle').data[0],
                         self.data.sensor('encoder_velocity').data[0]], dtype=np.float64)

    def _info(self):
        return {'elapsed_time': self.steps * self.dt,
                'upright_time': self.upright_steps * self.dt,
                'angle_deg': float(np.rad2deg(self.data.qpos[0])),
                'angular_velocity': float(self.data.qvel[0]),
                'commanded_torque': self.requested_torque,
                'delayed_torque': float(self.data.ctrl[0]),
                'applied_torque': float(self.data.sensor('applied_motor_torque').data[0]),
                'shaft_speed': float(self.data.qvel[0]),
                'commanded_current': self.requested_torque / self.torque_constant,
                'applied_current': float(self.data.sensor('applied_motor_torque').data[0]) / self.torque_constant,
                'peak_current': self.peak_current, 'mean_current': self.mean_current,
                'response_delay': self.delay_at(self.steps * self.dt),
                'first_crossing_time': self.first_crossing_time,
                'delay_phase': 'RAMPING DELAY' if self.delay_ramp_rate and self.steps * self.dt >= self.delay_ramp_start else 'CONSTANT DELAY'}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self.initial_angle + self.np_random.uniform(-self.reset_noise, self.reset_noise)
        self.data.qvel[0] = self.np_random.uniform(-self.reset_noise, self.reset_noise)
        self.steps = self.upright_steps = 0
        self.command_times, self.command_history = [], []
        self.requested_torque = self.peak_current = self.mean_current = 0.
        self.first_crossing_time = None
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Action must be a one-element finite torque command')
        self.requested_torque = float(np.clip(action, self.action_space.low, self.action_space.high)[0])
        start = self.steps * self.dt
        self.command_times.append(start)
        self.command_history.append(self.requested_torque)
        currents = []
        # Apply a time-stamped command history at physics resolution. Commands
        # remain zero until the first delayed command arrives. No future data is
        # used, and increasing delay cannot release an uncapped queued command.
        for substep in range(self.frame_skip):
            now = start + substep * self.model.opt.timestep
            source_time = now - self.delay_at(now)
            index = bisect_right(self.command_times, source_time + 1e-10) - 1
            old_command = self.command_history[index] if index >= 0 else 0.
            self.data.ctrl[0] = np.clip(old_command, -self.torque_limit, self.torque_limit)
            currents.append(float(self.data.ctrl[0]) / self.torque_constant)
            mujoco.mj_step(self.model, self.data)
        self.peak_current = float(np.max(np.abs(currents)))
        self.mean_current = float(np.mean(currents))
        # Refresh encoder outputs at the final state, after the integration step.
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        observation = self._observation()
        finite = np.isfinite(observation).all()
        crossed = finite and abs(observation[0]) >= self.fall_angle
        if crossed and self.first_crossing_time is None:
            self.first_crossing_time = self.steps * self.dt
        recovery = {'unrecoverable': False, 'braking_result': 'within angle limit', 'braking_time': 0.}
        if crossed:
            recovery = self.braking_probe()
        terminated = bool(not finite or (crossed and (recovery['unrecoverable'] or not self.require_unrecoverable)))
        if self.first_crossing_time is None:
            self.upright_steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        info = self._info()
        terminal_reward = info['upright_time'] if terminated else 0.
        reward = terminal_reward if self.terminal_reward_only else float(self.first_crossing_time is None)
        info.update(recovery)
        info.update(terminal_reward=terminal_reward,
                    reason='nonfinite state' if not finite else 'unrecoverable fall beyond angle limit' if terminated and recovery['unrecoverable'] else
                    'angle limit crossed' if terminated else 'time limit' if truncated else 'balancing')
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
