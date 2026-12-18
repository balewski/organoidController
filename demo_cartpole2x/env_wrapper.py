"""A planar cart with two passive pendulums, using Gymnasium's MuJoCo API."""

from pathlib import Path

import gymnasium as gym
from gymnasium.envs.mujoco import MujocoEnv
import mujoco
import numpy as np


DEFAULT_XML = Path(__file__).resolve().with_name("cartpole.xml")


def absolute_angles(observation):
    """Joint 2 is relative to link 1; both returned angles are world vertical angles."""
    return np.array([observation[1], observation[1] + observation[2]])


class _DoublePendulumPlant(MujocoEnv):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, xml_file, frame_skip, render_mode, reset_noise_scale, terminate_on_fall=True):
        self.reset_noise_scale = reset_noise_scale
        self.terminate_on_fall = terminate_on_fall
        super().__init__(
            str(xml_file), frame_skip,
            observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float64),
            render_mode=render_mode, width=800, height=640, camera_name="overview",
        )
        self.metadata = {"render_modes": ["rgb_array"], "render_fps": max(1, round(1 / self.dt))}
        if (self.model.nq, self.model.nv, self.model.nu) != (3, 3, 1):
            self.close()
            raise ValueError("Expected cart + two hinges, with only one cart actuator")
        self.fall_angle_deg = float(self.model.numeric("fall_angle_deg").data[0])
        if not np.isfinite(self.fall_angle_deg) or not 0 < self.fall_angle_deg < 90:
            self.close()
            raise ValueError("XML fall_angle_deg must be between 0 and 90")
        self.fall_angle = np.deg2rad(self.fall_angle_deg)
        pivot = self.model.body("pole").pos
        for name, sign in (("limit_minus", -1), ("limit_plus", 1)):
            site = self.model.site(name)
            angle = sign * self.fall_angle
            site.pos[:] = pivot + site.size[1] * np.array([np.sin(angle), 0, np.cos(angle)])
            site.quat[:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]

    def _get_obs(self):
        # [x, lower_angle, upper_relative_angle, x_dot, lower_rate, upper_relative_rate]
        return np.concatenate([self.data.qpos, self.data.qvel]).copy()

    def reset_model(self):
        noise = self.reset_noise_scale
        self.set_state(self.init_qpos + self.np_random.uniform(-noise, noise, 3),
                       self.init_qvel + self.np_random.uniform(-noise, noise, 3))
        return self._get_obs()

    def step(self, action):
        self.do_simulation(action, self.frame_skip)
        observation = self._get_obs()
        angles = absolute_angles(observation)
        finite = np.isfinite(observation).all()
        fallen = np.abs(angles) > self.fall_angle
        unhealthy = bool(not finite or fallen.any())
        terminated = bool(not finite or (self.terminate_on_fall and fallen.any()))
        info = {
            "reward_survive": float(not unhealthy),
            "unhealthy": unhealthy,
            "lower_angle_deg": float(np.rad2deg(angles[0])),
            "upper_angle_deg": float(np.rad2deg(angles[1])),
            "upper_relative_angle_deg": float(np.rad2deg(observation[2])),
            "applied_force": float(self.data.qfrc_actuator[0]),
            "fallen_links": [int(i + 1) for i in np.flatnonzero(fallen)],
        }
        return observation, float(not unhealthy), terminated, False, info


class DoubleCartPoleEnv(gym.Wrapper):
    """Six-state environment; sparse reward is upright seconds on the first fall.

    Both links must remain within the XML's angle limit relative to vertical.
    The upper hinge is unactuated and unrestricted; limits terminate an episode
    without mechanically stopping either link. With post_fall_seconds > 0,
    continue physics for that long after the first crossing, freeze survival
    time, and pay the terminal reward once when tracing finishes.
    """

    def __init__(self, xml_file=DEFAULT_XML, *, frame_skip=None, control_dt=None,
                 terminal_reward_only=True, reward_per_second=1.0,
                 max_episode_steps=400, render_mode="rgb_array", reset_noise_scale=0.03,
                 post_fall_seconds=0.0):
        xml_file = Path(xml_file).expanduser().resolve(strict=True)
        if frame_skip is not None and control_dt is not None:
            raise ValueError("Specify either frame_skip or control_dt, not both")
        if control_dt is not None:
            timestep = mujoco.MjModel.from_xml_path(str(xml_file)).opt.timestep
            ratio = control_dt / timestep
            if not np.isfinite(ratio) or ratio < 1:
                raise ValueError("control_dt must be finite and >= the physics timestep")
            frame_skip = round(ratio)
            if not np.isclose(ratio, frame_skip, rtol=0, atol=1e-8):
                raise ValueError(f"control_dt must be an integer multiple of {timestep:g} s")
        frame_skip = 25 if frame_skip is None else frame_skip
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer")
        if not np.isfinite(reward_per_second) or reward_per_second < 0:
            raise ValueError("reward_per_second must be finite and nonnegative")
        if not np.isfinite(reset_noise_scale) or reset_noise_scale < 0:
            raise ValueError("reset_noise_scale must be finite and nonnegative")
        if not np.isfinite(post_fall_seconds) or post_fall_seconds < 0:
            raise ValueError("post_fall_seconds must be finite and nonnegative")
        super().__init__(gym.wrappers.TimeLimit(
            _DoublePendulumPlant(xml_file, frame_skip, render_mode, reset_noise_scale,
                                 terminate_on_fall=post_fall_seconds == 0),
            max_episode_steps=max_episode_steps,
        ))
        self.fall_angle_deg = self.unwrapped.fall_angle_deg
        self.control_dt = float(self.unwrapped.dt)
        self.terminal_reward_only = terminal_reward_only
        self.reward_per_second = reward_per_second
        self.episode_steps = self.upright_steps = 0
        ratio = post_fall_seconds / self.control_dt
        self.post_fall_steps = round(ratio)
        if not np.isclose(ratio, self.post_fall_steps, rtol=0, atol=1e-8):
            self.close()
            raise ValueError("post_fall_seconds must be a multiple of the control timestep")
        self.first_fall_step = None
        self.phase = "BALANCING"

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        self.episode_steps = self.upright_steps = 0
        self.first_fall_step = None
        self.phase = "BALANCING"
        return observation, {**info, "control_dt": self.control_dt, "upright_time": 0.0}

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.episode_steps += 1
        if self.first_fall_step is None and info["unhealthy"]:
            self.first_fall_step = self.episode_steps
        if self.first_fall_step is None:
            self.upright_steps += 1
        trace_steps = (self.episode_steps - self.first_fall_step
                       if self.first_fall_step is not None else 0)
        trace_complete = (self.first_fall_step is not None and trace_steps >= self.post_fall_steps)
        terminated = bool(terminated or trace_complete)
        upright_time = self.upright_steps * self.control_dt
        terminal_reward = upright_time * self.reward_per_second if terminated else 0.0
        if self.terminal_reward_only:
            reward = terminal_reward
        else:
            reward = float(self.first_fall_step is None)
        info.update(control_dt=self.control_dt, episode_steps=self.episode_steps,
                    elapsed_time=self.episode_steps * self.control_dt,
                    upright_time=upright_time, terminal_reward=terminal_reward,
                    fall_angle_deg=self.fall_angle_deg,
                    first_fall_time=(None if self.first_fall_step is None
                                     else self.first_fall_step * self.control_dt),
                    post_fall_elapsed=trace_steps * self.control_dt,
                    trace_complete=trace_complete,
                    phase="POST-FALL TRACE" if self.first_fall_step is not None else self.phase)
        return observation, float(reward), terminated, truncated, info
