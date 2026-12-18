"""Gymnasium cart-pole with noisy angle sensing and delayed capped actuation."""

from bisect import bisect_right
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np

from sensors import AngleSensor

DEFAULT_XML = Path(__file__).resolve().with_name('cartpole.xml')


class CartPoleEnv(gym.Wrapper):
    def __init__(self, xml_file=DEFAULT_XML, *, frame_skip=None, control_dt=None,
                 terminal_reward_only=True, reward_per_second=1., max_episode_steps=1200,
                 render_mode='rgb_array', reset_noise_scale=0., initial_angle_deg=10.,
                 noise_deg=2., noise_start=3., angle_window=5, velocity_estimator='quadratic',
                 delay_schedule=((0., .01), (6., .05), (12., .1)), force_limit=None):
        xml_file = Path(xml_file).expanduser().resolve(strict=True)
        if frame_skip is not None and control_dt is not None:
            raise ValueError('Specify frame_skip or control_dt, not both')
        if control_dt is not None:
            timestep = mujoco.MjModel.from_xml_path(str(xml_file)).opt.timestep
            ratio = control_dt / timestep
            if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=0, atol=1e-8):
                raise ValueError('control_dt must be a positive integer multiple of the physics timestep')
            frame_skip = round(ratio)
        frame_skip = 25 if frame_skip is None else frame_skip
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError('frame_skip must be a positive integer')
        if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps < 1:
            raise ValueError('max_episode_steps must be a positive integer')
        if not np.isfinite([reward_per_second, reset_noise_scale, initial_angle_deg]).all() or min(reward_per_second, reset_noise_scale) < 0:
            raise ValueError('Initial state/reward settings must be finite; noise and reward rate nonnegative')
        schedule = np.asarray(delay_schedule, dtype=float)
        if (schedule.ndim != 2 or schedule.shape[1] != 2 or len(schedule) == 0
                or not np.isfinite(schedule).all() or np.any(schedule < 0)
                or schedule[0, 0] != 0 or np.any(np.diff(schedule[:, 0]) <= 0)):
            raise ValueError('Delay schedule must have increasing (time, delay) pairs starting at zero')
        super().__init__(gym.make('InvertedPendulum-v5', xml_file=str(xml_file), frame_skip=frame_skip,
                                 max_episode_steps=max_episode_steps, render_mode=render_mode,
                                 reset_noise_scale=0., width=800, height=600, camera_name='overview'))
        self.model, self.data = self.unwrapped.model, self.unwrapped.data
        if not np.allclose(self.model.actuator_gear[0], [1,0,0,0,0,0]):
            self.close()
            raise ValueError('Expected gear=1, so actions are cart force in N')
        self.guide_angle_deg = float(self.model.numeric('guide_angle_deg').data[0])
        self.loss_angle_deg = float(self.model.numeric('loss_angle_deg').data[0])
        self.fall_angle_deg = float(self.model.numeric('fall_angle_deg').data[0])
        if not 0 < self.guide_angle_deg < self.loss_angle_deg < self.fall_angle_deg < 90:
            self.close()
            raise ValueError('Require guide < control-loss < stop angles, between 0 and 90')
        self.initial_angle = np.deg2rad(initial_angle_deg)
        self.fall_angle = np.deg2rad(self.fall_angle_deg)
        if abs(self.initial_angle) + reset_noise_scale >= self.fall_angle:
            self.close()
            raise ValueError('Initial angle plus reset perturbation must be inside stop boundaries')
        self.max_episode_steps, self.reset_noise_scale = max_episode_steps, reset_noise_scale
        self.control_dt = float(self.unwrapped.dt)
        self.dt = self.control_dt
        self.delay_schedule = schedule
        self.noise_deg, self.noise_start = noise_deg, noise_start
        self.angle_window, self.velocity_estimator = angle_window, velocity_estimator
        try:
            self.sensor = AngleSensor(self.dt, noise_deg, noise_start, angle_window, velocity_estimator)
        except ValueError:
            self.close()
            raise
        self.terminal_reward_only, self.reward_per_second = terminal_reward_only, reward_per_second
        if force_limit is not None:
            if not np.isfinite(force_limit) or force_limit <= 0:
                self.close()
                raise ValueError('force_limit must be finite and positive')
            self.model.actuator_ctrlrange[0] = [-force_limit,force_limit]
            self.model.actuator_forcerange[0] = [-force_limit,force_limit]
        # Respect both XML command and physical force saturation.
        self.force_low = float(max(self.model.actuator_ctrlrange[0,0], self.model.actuator_forcerange[0,0]))
        self.force_high = float(min(self.model.actuator_ctrlrange[0,1], self.model.actuator_forcerange[0,1]))
        self.force_limit = max(abs(self.force_low), abs(self.force_high))
        self.slider_id = self.model.joint('slider').id
        self.track_min, self.track_max = map(float,self.model.joint('slider').range)
        self.action_space = gym.spaces.Box(self.force_low, self.force_high, shape=(1,), dtype=np.float64)
        self.metadata = {**self.unwrapped.metadata, 'render_fps': max(1,round(1 / self.dt))}
        pivot = self.model.body('pole').pos
        for name, sign in [('limit_minus',-1),('limit_plus',1)]:
            site = self.model.site(name)
            angle = sign * np.deg2rad(self.guide_angle_deg)
            site.pos[:] = pivot + site.size[1] * np.array([np.sin(angle),0,np.cos(angle)])
            site.quat[:] = [np.cos(angle/2),0,np.sin(angle/2),0]
        self._clear()

    def _clear(self):
        self.episode_steps = self.physics_steps = 0
        self.upright_time = 0.
        self.control_loss_time = None
        self.command_times, self.command_history = [], []
        self.commanded_force = self.peak_force = self.mean_force = 0.
        self.rail_limit_ever_active = False
        self.minimum_rail_margin = np.inf
        self.sensor.clear()
        self.done = False

    @property
    def spec(self):
        # This class constructs its own base environment instead of accepting
        # an existing env argument. It has no registered Gymnasium factory;
        # the stock base spec cannot recreate this composite wrapper.
        return None

    @property
    def elapsed_time(self):
        return self.physics_steps * float(self.model.opt.timestep)

    def delay_at(self, time):
        index = np.searchsorted(self.delay_schedule[:,0], time, side='right') - 1
        return float(self.delay_schedule[max(index,0),1])

    def _observation(self):
        return np.array([self.data.qpos[0], self.sensor.measured,
                         self.data.qvel[0], self.sensor.velocity], dtype=np.float64)

    def _rail_limit_active(self):
        return bool(np.any((self.data.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
                           & (self.data.efc_id == self.slider_id)))

    def _record_rail_status(self):
        self.minimum_rail_margin = min(self.minimum_rail_margin,
                                      float(self.data.qpos[0])-self.track_min,
                                      self.track_max-float(self.data.qpos[0]))
        self.rail_limit_ever_active |= self._rail_limit_active()

    def _info(self):
        return {'elapsed_time':self.elapsed_time, 'control_dt':self.dt, 'episode_steps':self.episode_steps,
                'upright_time':self.upright_time, 'angle_deg':float(np.rad2deg(self.data.qpos[1])),
                'angular_velocity':float(self.data.qvel[1]), 'cart_position':float(self.data.qpos[0]),
                'cart_velocity':float(self.data.qvel[0]), 'input_angle_deg':float(np.rad2deg(self.sensor.measured)),
                'input_velocity_deg_s':float(np.rad2deg(self.sensor.velocity)),
                'raw_velocity_deg_s':float(np.rad2deg(self.sensor.raw_velocity)),
                'smoothed_angle_deg':float(np.rad2deg(self.sensor.filtered)),
                'angle_noise_deg':float(np.rad2deg(self.sensor.noise)),
                'noise_amplitude_deg':self.noise_deg if self.elapsed_time >= self.noise_start else 0.,
                'commanded_force':self.commanded_force, 'applied_force':float(self.data.qfrc_actuator[0]),
                'peak_force':self.peak_force, 'mean_force':self.mean_force,
                'rail_margin':min(float(self.data.qpos[0])-self.track_min,self.track_max-float(self.data.qpos[0])),
                'minimum_rail_margin':self.minimum_rail_margin,
                'rail_limit_active':self._rail_limit_active(),
                'rail_limit_ever_active':self.rail_limit_ever_active,
                'response_delay':self.delay_at(self.elapsed_time),
                'control_lost':self.control_loss_time is not None, 'control_loss_time':self.control_loss_time}

    def reset(self, *, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        self._clear()
        qpos, qvel = np.array([0.,self.initial_angle]), np.zeros(2)
        if self.reset_noise_scale:
            qpos += self.np_random.uniform(-self.reset_noise_scale,self.reset_noise_scale,size=2)
            qvel += self.np_random.uniform(-self.reset_noise_scale,self.reset_noise_scale,size=2)
        self.unwrapped.set_state(qpos,qvel)
        self._record_rail_status()
        # Gymnasium may consume RNG draws even for zero reset noise. Begin a
        # separate seeded sensor stream so measurement noise matches the other demo.
        self.sensor_rng = np.random.default_rng(seed) if seed is not None else self.np_random
        self.sensor.sample(self.data.qpos[1], 0., self.sensor_rng)
        return self._observation(), self._info()

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode ended; call reset before stepping again')
        action = np.asarray(action,dtype=float)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError('Action must be a one-element finite cart-force command')
        self.commanded_force = float(np.clip(action[0],self.force_low,self.force_high))
        self.command_times.append(self.elapsed_time)
        self.command_history.append(self.commanded_force)
        forces = []
        terminated = False
        # Integrate directly rather than accepting the stock 0.2-rad stop:
        # command delays and true-angle boundaries are resolved every 2 ms.
        for _ in range(self.unwrapped.frame_skip):
            now = self.elapsed_time
            index = bisect_right(self.command_times, now-self.delay_at(now)+1e-10)-1
            self.data.ctrl[0] = self.command_history[index] if index >= 0 else 0.
            self.data.ctrl[0] = np.clip(self.data.ctrl[0],self.force_low,self.force_high)
            forces.append(float(self.data.ctrl[0]))
            mujoco.mj_step(self.model,self.data)
            self.physics_steps += 1
            self._record_rail_status()
            finite = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
            if finite and self.control_loss_time is None and abs(self.data.qpos[1]) > np.deg2rad(self.loss_angle_deg):
                self.control_loss_time = self.elapsed_time
            terminated = bool(not finite or abs(self.data.qpos[1]) > self.fall_angle)
            if terminated: break
            if self.control_loss_time is None: self.upright_time = self.elapsed_time
        self.peak_force, self.mean_force = float(np.max(np.abs(forces))), float(np.mean(forces))
        mujoco.mj_forward(self.model,self.data)
        self._record_rail_status()
        self.episode_steps += 1
        self.sensor.sample(self.data.qpos[1],self.elapsed_time,self.sensor_rng)
        truncated = bool(self.episode_steps >= self.max_episode_steps and not terminated)
        self.done = terminated or truncated
        info = self._info()
        terminal_reward = self.reward_per_second*self.upright_time if terminated else 0.
        reward = terminal_reward if self.terminal_reward_only else float(self.control_loss_time is None and not terminated)
        info.update(terminal_reward=terminal_reward, reason='nonfinite state' if not finite else
                    'true angle exceeded stop limit' if terminated else 'time limit' if truncated else 'balancing')
        return self._observation(), float(reward), terminated, truncated, info
