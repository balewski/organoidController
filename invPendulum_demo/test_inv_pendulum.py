"""Verify motor attachment, physical response, controller stability, and outputs."""

import unittest
import numpy as np

from controller import MotorPDController
from dashboard import PlotDashboard
from env_wrapper import MotorPendulumEnv


class MotorPendulumTests(unittest.TestCase):
    def test_single_fixed_motor_axis_with_direct_torque(self):
        env = MotorPendulumEnv(reset_noise=0)
        try:
            model = env.model
            self.assertEqual((model.nq, model.nv, model.nu), (1, 1, 1))
            self.assertEqual(model.body('pendulum').parentid[0], 0)
            self.assertEqual(model.actuator_trnid[0, 0], model.joint('motor_shaft').id)
            np.testing.assert_allclose(model.actuator_gear[0], [1, 0, 0, 0, 0, 0])
            env.reset(seed=7)
            pivot = env.data.body('pendulum').xpos.copy()
            for _ in range(10):
                env.step([-.3])
                np.testing.assert_allclose(env.data.body('pendulum').xpos, pivot)
        finally:
            env.close()

    def test_encoder_and_torque_saturation(self):
        env = MotorPendulumEnv(initial_angle_deg=0, reset_noise=0)
        try:
            env.reset(seed=7)
            observation, _, _, _, info = env.step([100])
            np.testing.assert_allclose(observation, [env.data.qpos[0], env.data.qvel[0]])
            self.assertTrue(env.observation_space.contains(observation))
            self.assertAlmostEqual(info['applied_torque'], 1)
            self.assertGreater(observation[0], 0)
            env.reset(seed=7)
            observation, _, _, _, info = env.step([-100])
            self.assertAlmostEqual(info['applied_torque'], -1)
            self.assertLess(observation[0], 0)
        finally:
            env.close()

    def test_balance_both_sides_at_both_control_intervals(self):
        for skip in [25, 50]:
            for angle in [-12., -8., 8., 12.]:
                env = MotorPendulumEnv(frame_skip=skip, max_steps=round(20 / (skip * .002)),
                                       initial_angle_deg=angle)
                try:
                    controller = MotorPDController(env.action_space)
                    observation, _ = env.reset(seed=7)
                    for _ in range(env.max_steps):
                        observation, reward, terminated, truncated, info = env.step(controller(observation))
                        self.assertFalse(terminated, (skip, angle))
                        self.assertEqual(reward, 0)
                    self.assertTrue(truncated)
                    self.assertLess(abs(info['angle_deg']), .2)
                finally:
                    env.close()

    def test_gravity_causes_a_fall_without_motor_torque(self):
        env = MotorPendulumEnv()
        try:
            observation, _ = env.reset(seed=7)
            initial = observation[0]
            for _ in range(100):
                observation, reward, terminated, truncated, info = env.step([0])
                if terminated or truncated:
                    break
                self.assertEqual(reward, 0)
            self.assertTrue(terminated)
            self.assertGreater(observation[0], initial)
            self.assertAlmostEqual(reward, (env.steps - 1) * env.dt)
            self.assertGreater(reward, 0)
            env.reset(seed=7)
            self.assertEqual(env.steps, 0)
            self.assertEqual(env.upright_steps, 0)
        finally:
            env.close()

    def test_dense_reward_and_time_limit(self):
        env = MotorPendulumEnv(max_steps=1, terminal_reward_only=False)
        try:
            observation, _ = env.reset(seed=7)
            _, reward, terminated, truncated, _ = env.step(MotorPDController(env.action_space)(observation))
            self.assertEqual(reward, 1)
            self.assertFalse(terminated)
            self.assertTrue(truncated)
        finally:
            env.close()

    def test_dashboard_and_fixed_angle_guides(self):
        env = PlotDashboard(MotorPendulumEnv(), duration=20)
        try:
            observation, _ = env.reset(seed=7)
            guide = env.unwrapped.data.site('limit_plus').xpos.copy()
            _, _, _, _, info = env.step(MotorPDController(env.action_space)(observation))
            np.testing.assert_allclose(env.unwrapped.data.site('limit_plus').xpos, guide)
            self.assertEqual(env.samples[-1][-1], info['applied_torque'])
            self.assertEqual(env.render().shape, (960, 800, 3))
        finally:
            env.close()

    def test_invalid_initial_state_and_timing_are_rejected(self):
        for kwargs in [{'frame_skip': 0}, {'frame_skip': True}, {'max_steps': 0},
                       {'initial_angle_deg': 20}, {'reset_noise': -.1}]:
            with self.assertRaises(ValueError):
                MotorPendulumEnv(**kwargs)


if __name__ == '__main__':
    unittest.main()
