"""Run inside the image: rl-py -m unittest -v test_cartpole.py."""

import unittest

import numpy as np

from dashboard import PlotDashboard
from env_wrapper import CartPoleEnv
from run_demo import pd_action


class CartPoleTests(unittest.TestCase):
    def setUp(self):
        self.env = CartPoleEnv()
        self.env.reset(seed=7)

    def tearDown(self):
        self.env.close()

    def set_angle(self, angle):
        self.env.unwrapped.set_state(np.array([0., np.deg2rad(angle)]), np.zeros(2))

    def test_fifteen_degree_health_replaces_stock_threshold(self):
        self.set_angle(13)  # Greater than the stock 0.2 rad threshold.
        _, reward, terminated, _, info = self.env.step(np.zeros(1))
        self.assertFalse(terminated)
        self.assertEqual(reward, 0)
        self.assertEqual(info["reward_survive"], 1)
        self.set_angle(16)
        _, reward, terminated, _, info = self.env.step(np.zeros(1))
        self.assertTrue(terminated)
        self.assertAlmostEqual(reward, .05)
        self.assertEqual(info["reward_survive"], 0)

    def test_guides_follow_cart_without_following_pole_rotation(self):
        base = self.env.unwrapped
        for name in ["limit_minus", "limit_plus"]:
            before = base.data.site(name).xpos.copy()
            rotation = base.data.site(name).xmat.copy()
            qpos = base.data.qpos.copy()
            qpos += [.3, .1]
            base.set_state(qpos, np.zeros(2))
            np.testing.assert_allclose(base.data.site(name).xpos - before, [.3, 0, 0], atol=1e-10)
            np.testing.assert_allclose(base.data.site(name).xmat, rotation, atol=1e-10)

    def test_default_weak_control_falls_naturally_near_fifteen_seconds(self):
        obs, _ = self.env.reset(seed=7)
        for _ in range(400):
            obs, reward, terminated, truncated, info = self.env.step(pd_action(obs, self.env.action_space))
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertGreater(info["elapsed_time"], 14)
        self.assertLess(info["elapsed_time"], 17)
        self.assertAlmostEqual(reward, info["elapsed_time"] - .05)

    def test_applied_force_is_saturated_and_dashboard_resets(self):
        dashboard = PlotDashboard(self.env, duration=20)
        dashboard.reset(seed=7)
        _, _, _, _, info = dashboard.step(np.array([1000.]))
        self.assertAlmostEqual(info["applied_force"], 100)
        self.assertEqual(dashboard.samples[-1][3], info["applied_force"])
        frame = dashboard.render()
        self.assertEqual(frame.shape, (920, 800, 3))
        self.assertEqual(frame.dtype, np.uint8)
        dashboard.reset(seed=7)
        self.assertEqual(len(dashboard.samples), 1)
        self.assertEqual(dashboard.samples[0][0], 0)

    def test_stronger_reference_balances_at_both_control_intervals(self):
        for dt in [.05, .1]:
            env = CartPoleEnv(control_dt=dt, max_episode_steps=round(20 / dt))
            try:
                obs, _ = env.reset(seed=7)
                for _ in range(round(20 / dt)):
                    obs, _, terminated, truncated, _ = env.step(
                        pd_action(obs, env.action_space, [.523, 221.653, 4.659, 83.042]))
                    self.assertFalse(terminated)
                self.assertTrue(truncated)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
