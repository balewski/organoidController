"""Check the connected passive upper hinge, state contract, rewards, and video frame."""

import unittest
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from dashboard import PlotDashboard
from env_wrapper import DoubleCartPoleEnv, absolute_angles
from run_demo import pd_action
from controllers import BalanceController, ScheduledFallController
from recorder import ExactFrameRecordVideo


class DoublePendulumTests(unittest.TestCase):
    def setUp(self):
        self.env = DoubleCartPoleEnv()
        self.env.reset(seed=7)

    def tearDown(self):
        self.env.close()

    def test_identical_links_and_passive_connected_hinge(self):
        model = self.env.unwrapped.model
        self.assertEqual((model.nq, model.nv, model.nu), (3, 3, 1))
        self.assertEqual(model.body("pole2").parentid[0], model.body("pole").id)
        np.testing.assert_allclose(model.body("pole2").pos, [0, 0, 2.4])
        self.assertAlmostEqual(float(model.body("pole").mass[0]), 4)
        self.assertAlmostEqual(float(model.body("pole2").mass[0]), 4)
        for first, second in [("cpole", "cpole2"), ("top_ball", "top_ball2")]:
            np.testing.assert_allclose(model.geom(first).size, model.geom(second).size)
        joint = model.joint("hinge2")
        self.assertFalse(joint.limited[0])
        self.assertEqual(joint.stiffness[0], 0)
        self.assertEqual(model.dof_damping[2], 0)
        self.assertEqual(model.dof_frictionloss[2], 0)

    def test_observation_contract_and_passive_motion(self):
        base = self.env.unwrapped
        base.set_state(np.array([0., 0., .1]), np.zeros(3))
        obs, _, _, _, _ = self.env.step(np.zeros(1))
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertEqual(obs.shape, (6,))
        self.assertGreater(abs(obs[5]), 1e-4)
        np.testing.assert_array_equal(base.data.qfrc_actuator[1:], [0, 0])
        self.assertEqual(pd_action(obs, self.env.action_space).shape, (1,))

    def test_absolute_upper_angle_controls_termination_and_reward(self):
        base = self.env.unwrapped
        base.set_state(np.zeros(3), np.zeros(3))
        self.env.step(np.zeros(1))
        # Both joint angles below 15 deg, but the upper world angle is 20 deg.
        base.set_state(np.deg2rad([0., 10., 10.]), np.zeros(3))
        obs, reward, terminated, _, info = self.env.step(np.zeros(1))
        self.assertTrue(terminated)
        self.assertEqual(info["fallen_links"], [2])
        self.assertAlmostEqual(reward, .05)
        self.assertGreater(np.rad2deg(absolute_angles(obs)[1]), 15)

    def test_time_limit_and_reset(self):
        env = DoubleCartPoleEnv(max_episode_steps=2, reset_noise_scale=0)
        try:
            env.reset(seed=7)
            env.step(np.zeros(1))
            _, reward, terminated, truncated, info = env.step(np.zeros(1))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(reward, 0)
            self.assertAlmostEqual(info["upright_time"], .1)
            env.reset(seed=7)
            self.assertEqual(env.episode_steps, 0)
        finally:
            env.close()

    def test_dashboard_has_both_absolute_angles_and_actual_force(self):
        dashboard = PlotDashboard(self.env, duration=20)
        obs, _ = dashboard.reset(seed=7)
        np.testing.assert_allclose(dashboard.samples[-1][2:4], np.rad2deg(absolute_angles(obs)))
        _, _, _, _, info = dashboard.step(np.array([1000.]))
        self.assertAlmostEqual(info["applied_force"], 100)
        self.assertEqual(dashboard.samples[-1][4], info["applied_force"])
        self.assertEqual(dashboard.render().shape, (1120, 800, 3))

    def test_balance_push_and_exact_half_second_trace(self):
        for dt in [.05, .1]:
            env = DoubleCartPoleEnv(control_dt=dt, post_fall_seconds=.5)
            try:
                schedule = ScheduledFallController(BalanceController(env), env.action_space)
                obs, _ = env.reset(seed=7)
                elapsed = 0.
                rewards = []
                while elapsed < 10:
                    action, env.phase = schedule(obs, elapsed)
                    if elapsed >= 5 - 1e-9 and elapsed < 5.3 - 1e-9:
                        self.assertAlmostEqual(action[0], 100)
                    obs, reward, terminated, truncated, info = env.step(action)
                    elapsed = info["elapsed_time"]
                    rewards.append(reward)
                    if elapsed <= 5:
                        self.assertIsNone(info["first_fall_time"])
                        self.assertLess(np.max(np.abs(absolute_angles(obs))), np.deg2rad(15))
                    np.testing.assert_array_equal(env.unwrapped.data.qfrc_actuator[1:], [0, 0])
                    if terminated or truncated:
                        break
                self.assertTrue(info["trace_complete"])
                self.assertGreater(info["first_fall_time"], 5)
                self.assertAlmostEqual(info["elapsed_time"] - info["first_fall_time"], .5)
                self.assertTrue(all(value == 0 for value in rewards[:-1]))
                self.assertAlmostEqual(rewards[-1], info["first_fall_time"] - dt)
            finally:
                env.close()

    def test_survival_freezes_after_fall_even_if_pose_recovers(self):
        env = DoubleCartPoleEnv(post_fall_seconds=.5, reset_noise_scale=0)
        try:
            env.reset(seed=7)
            env.step(np.zeros(1))
            env.unwrapped.set_state(np.deg2rad([0, 0, 16]), np.zeros(3))
            _, reward, terminated, _, info = env.step(np.zeros(1))
            self.assertFalse(terminated)
            self.assertEqual(reward, 0)
            self.assertAlmostEqual(info["first_fall_time"], .1)
            # Set an upright pose only to test that survival/reward never restart.
            env.unwrapped.set_state(np.zeros(3), np.zeros(3))
            for i in range(10):
                _, reward, terminated, _, info = env.step(np.zeros(1))
                self.assertAlmostEqual(info["upright_time"], .05)
                self.assertEqual(terminated, i == 9)
            self.assertAlmostEqual(reward, .05)
            env.reset(seed=7)
            self.assertIsNone(env.first_fall_step)
        finally:
            env.close()

    def test_balance_for_five_seconds_across_seeds(self):
        controller = BalanceController(self.env)
        for seed in range(20):
            obs, _ = self.env.reset(seed=seed)
            for _ in range(100):
                obs, _, terminated, truncated, _ = self.env.step(controller(obs))
                self.assertFalse(terminated, f"seed={seed}")
                self.assertFalse(truncated)

    def test_video_encoder_preserves_the_last_trace_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = ExactFrameRecordVideo(self.env, folder, fps=20, name_prefix="precision-test")
            recorder.start_recording("precision-test")
            recorder.recorded_frames = [np.full((32, 32, 3), i, dtype=np.uint8) for i in range(118)]
            recorder.stop_recording()
            path = Path(folder) / "precision-test.mp4"
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)
            ], text=True))
            self.assertEqual(int(probe["streams"][0]["nb_read_frames"]), 118)


if __name__ == "__main__":
    unittest.main()
