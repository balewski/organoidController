"""MuJoCo wheel/contact dynamics and two downward optical reflectance sensors."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from track import Track


class LineFollowerEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, *, frame_skip=25, max_steps=1200, laps=1, sensor_noise=0.005,
                 line_width=.06, render_mode="rgb_array"):
        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        if not isinstance(max_steps, int) or max_steps < 1 or laps <= 0 or sensor_noise < 0 or not np.isfinite([laps, sensor_noise]).all():
            raise ValueError("Invalid duration, laps, or sensor noise")
        if render_mode not in (None, 'rgb_array'):
            raise ValueError("Supported render modes are None and rgb_array")
        self.track = Track(width=line_width)
        xml = Path(__file__).resolve().with_name("robot.xml").read_text()
        self.model = mujoco.MjModel.from_xml_string(xml, {"track.xml": self.track.xml()})
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.dt = float(frame_skip * self.model.opt.timestep)
        self.metadata = {**type(self).metadata, "render_fps": max(1, round(1 / self.dt))}
        self.render_mode = render_mode
        self.max_steps, self.target_laps, self.sensor_noise = max_steps, laps, sensor_noise
        self.action_space = gym.spaces.Box(0., 14., shape=(2,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(0., 1., shape=(2,), dtype=np.float64)
        self.renderer = self.close_renderer = None
        self.steps = 0
        self.progress = 0.
        self.lost_steps = 0
        self.last_action = np.zeros(2)

    def _sensors(self):
        readings = []
        for name in ("sensor_left", "sensor_right"):
            site = self.data.site(name)
            direction = -site.xmat.reshape(3, 3)[:, 2]
            if direction[2] >= -.1 or site.xpos[2] < 0 or site.xpos[2] > .08:
                readings.append(.92)
                continue
            hit = site.xpos + direction * (-site.xpos[2] / direction[2])
            readings.append(self.track.reflectance(hit[:2]))
        return np.clip(np.asarray(readings) + self.np_random.normal(0, self.sensor_noise, 2), 0, 1)

    def _info(self):
        xy = self.data.body("robot").xpos[:2].copy()
        _, error, position = self.track.nearest(xy)
        return {"elapsed_time": self.steps * self.dt, "robot_xy": xy,
                "cross_track_error": error, "track_position": position,
                "laps": max(0., self.progress / self.track.length),
                "wheel_speeds": self.data.qvel[6:8].copy(),
                "motor_torques": self.data.actuator_force.copy(),
                "wheel_commands": self.last_action.copy()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        index = int(options.get("start_index", 0)) % len(self.track.points)
        point = self.track.points[index]
        tangent = self.track.segments[index] / self.track.lengths[index]
        normal = np.array([-tangent[1], tangent[0]])
        lateral = float(options.get("lateral_offset", 0.))
        yaw = float(np.arctan2(tangent[1], tangent[0]) + options.get("heading_offset", 0.))
        self.data.qpos[:3] = [*(point + lateral * normal), .065]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(self.model, self.data)
        # Let the wheels/caster settle before starting the experiment clock.
        mujoco.mj_step(self.model, self.data, nstep=150)
        self.data.time = 0.
        self.steps = self.lost_steps = 0
        self.progress = 0.
        self.last_action = np.zeros(2)
        self.previous_position = self.track.nearest(self.data.body("robot").xpos[:2])[2]
        return self._sensors(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Action must contain two finite wheel speed commands")
        self.last_action = np.clip(action, self.action_space.low, self.action_space.high)
        self.data.ctrl[:] = self.last_action
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1
        info = self._info()
        change = (info["track_position"] - self.previous_position + self.track.length / 2) % self.track.length - self.track.length / 2
        self.progress += change
        self.previous_position = info["track_position"]
        info["laps"] = max(0., self.progress / self.track.length)
        self.lost_steps = self.lost_steps + 1 if abs(info["cross_track_error"]) > .15 else 0
        tipped = self.data.body("robot").xmat.reshape(3, 3)[2, 2] < .5
        success = info["laps"] >= self.target_laps
        lost = self.lost_steps * self.dt >= .5
        finite = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        terminated = bool(success or lost or tipped or not finite)
        truncated = self.steps >= self.max_steps and not terminated
        info.update(success=bool(success), reason=("lap complete" if success else "line lost" if lost else
                    "robot tipped" if tipped else "nonfinite state" if not finite else "time limit" if truncated else "running"))
        return self._sensors(), float(change), terminated, truncated, info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=600, width=800)
        self.renderer.update_scene(self.data, camera="overview")
        return self.renderer.render().copy()

    def closeup(self):
        if self.close_renderer is None:
            self.close_renderer = mujoco.Renderer(self.model, height=220, width=220)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.data.body("robot").xpos
        camera.distance = .5
        camera.azimuth, camera.elevation = 90, -75
        self.close_renderer.update_scene(self.data, camera=camera)
        return self.close_renderer.render().copy()

    def close(self):
        for renderer in (self.renderer, self.close_renderer):
            if renderer is not None:
                renderer.close()
        self.renderer = self.close_renderer = None
