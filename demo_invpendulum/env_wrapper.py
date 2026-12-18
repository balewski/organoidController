"""Fixed motor pendulum with a noisy encoder and delayed, current-limited drive."""

from bisect import bisect_right
from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

DEFAULT_XML = Path(__file__).resolve().with_name('pendulum.xml')


class MotorPendulumEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}

    def __init__(self, xml_file=DEFAULT_XML, *, frame_skip=25, max_steps=1200,
                 initial_angle_deg=10., terminal_reward_only=True,
                 render_mode='rgb_array', noise_deg=2., noise_start=3.,
                 delay_schedule=((0., .01), (6., .05), (12., .1)),
                 current_limit=None, torque_constant=None, recovery_margin=1.1,
                 angle_window=5, velocity_estimator='quadratic'):
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if isinstance(angle_window, bool) or not isinstance(angle_window, int) or angle_window < 1:
            raise ValueError('angle_window must be a positive integer')
        self.angle_window = angle_window
        if velocity_estimator not in ('quadratic', 'angle_mean'):
            raise ValueError('velocity_estimator must be quadratic or angle_mean')
        if velocity_estimator == 'quadratic' and angle_window < 3:
            raise ValueError('Quadratic fitting requires an angle window of at least 3')
        self.velocity_estimator = velocity_estimator
        if not np.isfinite([initial_angle_deg, noise_deg, noise_start, recovery_margin]).all():
            raise ValueError('Initial angle, noise settings, and recovery margin must be finite')
        if min(noise_deg, noise_start) < 0 or recovery_margin <= 1:
            raise ValueError('Noise settings must be nonnegative; recovery margin must exceed 1')
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Supported render modes are None and rgb_array')
        schedule = np.asarray(delay_schedule, dtype=float)
        if (schedule.ndim != 2 or schedule.shape[1] != 2 or len(schedule) == 0
                or not np.isfinite(schedule).all() or np.any(schedule < 0)
                or schedule[0, 0] != 0 or np.any(np.diff(schedule[:, 0]) <= 0)):
            raise ValueError('Delay schedule must contain increasing (time, delay) pairs starting at time 0')
        self.delay_schedule = schedule
        self.model = mujoco.MjModel.from_xml_path(str(Path(xml_file).expanduser().resolve(strict=True)))
        if (self.model.nq, self.model.nv, self.model.nu) != (1, 1, 1):
            raise ValueError('Expected exactly one motor-shaft hinge and one actuator')
        if not np.allclose(self.model.actuator_gear[0], [1, 0, 0, 0, 0, 0]):
            raise ValueError('Current conversion requires direct drive with gear=1')
        self.torque_constant = float(self.model.numeric('torque_constant').data[0]
                                     if torque_constant is None else torque_constant)
        if not np.isfinite(self.torque_constant) or self.torque_constant <= 0:
            raise ValueError('Torque constant must be finite and positive')
        self.guide_angle_deg = float(self.model.numeric('guide_angle_deg').data[0])
        self.loss_angle_deg = float(self.model.numeric('loss_angle_deg').data[0])
        self.fall_angle_deg = float(self.model.numeric('fall_angle_deg').data[0])
        if not 0 < self.guide_angle_deg < self.loss_angle_deg < self.fall_angle_deg < 90:
            raise ValueError('Require 0 < guide angle < loss angle < stop angle < 90 degrees')
        self.fall_angle = np.deg2rad(self.fall_angle_deg)
        self.initial_angle = float(np.deg2rad(initial_angle_deg))
        if abs(self.initial_angle) >= self.fall_angle:
            raise ValueError('Initial angle must lie inside the stop limits')
        # At rest, qfrc_bias is the torque needed to cancel gravity. To move
        # inward, the motor must also overcome Coulomb friction. Equality only
        # holds the state; a 10% reserve supplies positive restoring acceleration.
        probe = mujoco.MjData(self.model)
        gravity = []
        for sign in (-1, 1):
            probe.qpos[0] = sign * np.deg2rad(self.guide_angle_deg)
            mujoco.mj_forward(self.model, probe)
            gravity.append(abs(float(probe.qfrc_bias[0])))
        self.gravity_torque_at_guide = max(gravity)
        self.breakaway_torque = self.gravity_torque_at_guide + float(self.model.dof_frictionloss[0])
        self.breakaway_current = self.breakaway_torque / self.torque_constant
        self.recovery_margin = recovery_margin
        self.calculated_current_limit = recovery_margin * self.breakaway_current
        self.current_limit = float(self.calculated_current_limit if current_limit is None else current_limit)
        if not np.isfinite(self.current_limit) or self.current_limit <= 0:
            raise ValueError('Current limit must be finite and positive')
        self.torque_limit = self.torque_constant * self.current_limit
        self.model.actuator_ctrlrange[0] = [-self.torque_limit, self.torque_limit]
        self.model.actuator_forcerange[0] = [-self.torque_limit, self.torque_limit]
        self.model.actuator_ctrllimited[0] = self.model.actuator_forcelimited[0] = True
        self.data = mujoco.MjData(self.model)
        self.frame_skip, self.max_steps = frame_skip, max_steps
        self.dt = float(frame_skip * self.model.opt.timestep)
        self.metadata = {**type(self).metadata, 'render_fps': max(1, round(1 / self.dt))}
        self.noise_deg, self.noise_start = noise_deg, noise_start
        self.terminal_reward_only = terminal_reward_only
        pivot = self.model.body('pendulum').pos
        for name, sign in [('limit_minus', -1), ('limit_plus', 1)]:
            site = self.model.site(name)
            angle = sign * np.deg2rad(self.guide_angle_deg)
            site.pos[:] = pivot + site.size[1] * np.array([np.sin(angle), 0, np.cos(angle)])
            site.quat[:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        self.action_space = gym.spaces.Box(-self.torque_limit, self.torque_limit, shape=(1,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float64)
        self.render_mode, self.renderer = render_mode, None
        self._clear()

    def _clear(self):
        self.steps = self.physics_steps = 0
        self.upright_time = 0.
        self.control_loss_time = None
        self.command_times, self.command_history = [], []
        self.requested_torque = self.peak_current = self.mean_current = 0.
        self.encoder_noise = 0.
        self.raw_velocity = 0.
        self.angle_history = deque(maxlen=self.angle_window)
        self.angle_times = deque(maxlen=self.angle_window)
        self.encoder_time = 0.
        self.smoothed_angle = 0.
        self.measured = np.zeros(2)
        self.done = False

    @property
    def elapsed_time(self):
        return self.physics_steps * float(self.model.opt.timestep)

    def delay_at(self, time):
        index = np.searchsorted(self.delay_schedule[:, 0], time, side='right') - 1
        return float(self.delay_schedule[max(index, 0), 1])

    def _sample_encoder(self, interval=None):
        # Sample once per controller tick; render/info never draw fresh noise.
        amplitude = self.noise_deg if self.elapsed_time >= self.noise_start else 0.
        self.encoder_noise = float(np.deg2rad(self.np_random.uniform(-amplitude, amplitude))) if amplitude else 0.
        angle = float(self.data.qpos[0]) + self.encoder_noise
        self.raw_velocity = 0. if interval is None else (angle - self.measured[0]) / interval
        # Only current/past measurements are retained. A quadratic is evaluated
        # at the newest timestamp, never at the center or a future timestamp.
        previous_average = self.smoothed_angle
        self.encoder_time += 0. if interval is None else interval
        self.angle_history.append(angle)
        self.angle_times.append(self.encoder_time)
        if self.velocity_estimator == 'quadratic' and len(self.angle_history) > 1:
            x = (np.asarray(self.angle_times) - self.encoder_time) / self.dt
            design = np.vander(x, N=min(3, len(x)), increasing=True)
            coefficients = np.linalg.lstsq(design, np.asarray(self.angle_history), rcond=None)[0]
            self.smoothed_angle = float(coefficients[0])
            velocity = float(coefficients[1] / self.dt)
        else:
            self.smoothed_angle = float(np.mean(self.angle_history))
            velocity = 0. if interval is None else (self.smoothed_angle - previous_average) / interval
        self.measured = np.array([angle, velocity], dtype=np.float64)

    def _observation(self):
        return self.measured.copy()

    def _info(self):
        torque = float(self.data.sensor('applied_motor_torque').data[0])
        return {'elapsed_time': self.elapsed_time, 'upright_time': self.upright_time,
                'angle_deg': float(np.rad2deg(self.data.qpos[0])),
                'angular_velocity': float(self.data.qvel[0]),
                'input_angle_deg': float(np.rad2deg(self.measured[0])),
                'input_velocity_deg_s': float(np.rad2deg(self.measured[1])),
                'raw_velocity_deg_s': float(np.rad2deg(self.raw_velocity)),
                'smoothed_angle_deg': float(np.rad2deg(self.smoothed_angle)),
                'angle_noise_deg': float(np.rad2deg(self.encoder_noise)),
                'noise_amplitude_deg': self.noise_deg if self.elapsed_time >= self.noise_start else 0.,
                'commanded_torque': self.requested_torque, 'applied_torque': torque,
                'commanded_current': self.requested_torque / self.torque_constant,
                'applied_current': torque / self.torque_constant,
                'peak_current': self.peak_current, 'mean_current': self.mean_current,
                'response_delay': self.delay_at(self.elapsed_time),
                'control_lost': self.control_loss_time is not None,
                'control_loss_time': self.control_loss_time}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = self.initial_angle
        self.data.qvel[0] = 0.
        self._clear()
        mujoco.mj_forward(self.model, self.data)
        self._sample_encoder()
        return self._observation(), self._info()

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode ended; call reset before stepping again')
        action = np.asarray(action, dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Action must be a one-element finite torque command')
        self.requested_torque = float(np.clip(action[0], -self.torque_limit, self.torque_limit))
        start = self.elapsed_time
        self.command_times.append(start)
        self.command_history.append(self.requested_torque)
        currents = []
        terminated = False
        for _ in range(self.frame_skip):
            now = self.elapsed_time
            index = bisect_right(self.command_times, now - self.delay_at(now) + 1e-10) - 1
            old_command = self.command_history[index] if index >= 0 else 0.
            self.data.ctrl[0] = np.clip(old_command, -self.torque_limit, self.torque_limit)
            currents.append(float(self.data.ctrl[0]) / self.torque_constant)
            mujoco.mj_step(self.model, self.data)
            self.physics_steps += 1
            finite = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
            if finite and self.control_loss_time is None and abs(self.data.qpos[0]) > np.deg2rad(self.loss_angle_deg):
                self.control_loss_time = self.elapsed_time
            terminated = bool(not finite or abs(self.data.qpos[0]) > self.fall_angle)
            if terminated:
                break
            if self.control_loss_time is None:
                self.upright_time = self.elapsed_time
        self.peak_current = float(np.max(np.abs(currents)))
        self.mean_current = float(np.mean(currents))
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self._sample_encoder(self.elapsed_time - start)
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        info = self._info()
        terminal_reward = self.upright_time if terminated else 0.
        reward = terminal_reward if self.terminal_reward_only else float(self.control_loss_time is None and not terminated)
        info.update(terminal_reward=terminal_reward,
                    reason='nonfinite state' if not finite else 'true angle exceeded stop limit' if terminated else
                    'time limit' if truncated else 'balancing')
        return self._observation(), float(reward), terminated, bool(truncated), info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=600, width=800)
        self.renderer.update_scene(self.data, camera='overview')
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
