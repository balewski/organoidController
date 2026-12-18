"""Gymnasium's MuJoCo cart-pole with local physics and sparse rewards."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


DEFAULT_XML = Path(__file__).resolve().with_name("cartpole.xml")


class CartPoleEnv(gym.Wrapper):
    """Wrap InvertedPendulum-v5 with a configurable control interval.

    Terminal-only reward = reward_per_second * upright_time, paid on a fall
    (termination), never on a time-limit truncation. Upright time counts healthy
    control steps; the failing interval is excluded. This measures survival to
    control-step resolution, not the exact crossing time inside a physics step.
    """

    def __init__(
        self,
        xml_file=DEFAULT_XML,
        *,
        frame_skip=None,
        control_dt=None,
        terminal_reward_only=True,
        reward_per_second=1.0,
        max_episode_steps=400,
        render_mode="rgb_array",
        reset_noise_scale=0.03,
    ):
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
                raise ValueError(
                    f"control_dt must be an integer multiple of {timestep:g} seconds"
                )
        if frame_skip is None:
            frame_skip = 25
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        if isinstance(max_episode_steps, bool) or not isinstance(max_episode_steps, int) or max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer")
        if not np.isfinite(reward_per_second) or reward_per_second < 0:
            raise ValueError("reward_per_second must be finite and nonnegative")
        if not np.isfinite(reset_noise_scale) or reset_noise_scale < 0:
            raise ValueError("reset_noise_scale must be finite and nonnegative")
        super().__init__(gym.make(
            "InvertedPendulum-v5",
            xml_file=str(xml_file),
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            reset_noise_scale=reset_noise_scale,
            width=800,
            height=560,
            camera_name="overview",
        ))
        model = self.unwrapped.model
        self.fall_angle_deg = float(model.numeric("fall_angle_deg").data[0])
        if not np.isfinite(self.fall_angle_deg) or not 0 < self.fall_angle_deg < 90:
            self.env.close()
            raise ValueError("XML fall_angle_deg must be between 0 and 90")
        self.fall_angle = np.deg2rad(self.fall_angle_deg)
        # Sites have no mass/collisions. Update the guides from the same angle
        # used for termination so XML threshold edits cannot leave stale guides.
        pivot = model.body("pole").pos
        for name, sign in (("limit_minus", -1), ("limit_plus", 1)):
            site = model.site(name)
            half_length = site.size[1]
            angle = sign * self.fall_angle
            site.pos[:] = pivot + half_length * np.array([np.sin(angle), 0, np.cos(angle)])
            site.quat[:] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
        self.terminal_reward_only = terminal_reward_only
        self.reward_per_second = reward_per_second
        self.control_dt = float(self.unwrapped.dt)
        self.episode_steps = 0
        self.upright_steps = 0

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        self.episode_steps = 0
        self.upright_steps = 0
        return observation, {**info, "control_dt": self.control_dt, "upright_time": 0.0}

    def step(self, action):
        observation, _, _, truncated, info = self.env.step(action)
        # The stock environment hardcodes 0.2 rad; replace its health decision
        # with the XML's visible angular limits while preserving TimeLimit.
        terminated = bool(not np.isfinite(observation).all()
                          or abs(observation[1]) > self.fall_angle)
        reward = float(not terminated)
        info["reward_survive"] = reward
        self.episode_steps += 1
        if not terminated:
            self.upright_steps += 1
        upright_time = self.upright_steps * self.control_dt
        terminal_reward = upright_time * self.reward_per_second if terminated else 0.0
        if self.terminal_reward_only:
            reward = terminal_reward
        info = {
            **info,
            "control_dt": self.control_dt,
            "episode_steps": self.episode_steps,
            "elapsed_time": self.episode_steps * self.control_dt,
            "upright_time": upright_time,
            "terminal_reward": terminal_reward,
            "fall_angle_deg": self.fall_angle_deg,
            "applied_force": float(self.unwrapped.data.qfrc_actuator[0]),
        }
        return observation, float(reward), terminated, truncated, info
