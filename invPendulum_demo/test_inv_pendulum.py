"""Verify motor attachment, physical response, controller stability, and outputs."""

import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np

from controller import MotorPDController
from dashboard import PlotDashboard
from env_wrapper import MotorPendulumEnv
from recorder import ExactFrameRecordVideo, ImageSequenceClip


class MotorPendulumTests(unittest.TestCase):
    def test_recording_preserves_every_frame_including_terminal_state(self):
        frames = [np.full((2, 2, 3), i % 256, dtype=np.uint8) for i in range(262)]
        captured = []
        def capture(clip, *args, **kwargs):
            captured.extend(clip.iter_frames())
        with TemporaryDirectory() as folder:
            recorder = ExactFrameRecordVideo(MotorPendulumEnv(), folder, gc_trigger=None)
            recorder.start_recording('frame-index-test')
            recorder.recorded_frames = frames
            try:
                with patch.object(ImageSequenceClip, 'write_videofile', capture):
                    recorder.stop_recording()
                self.assertEqual(len(captured), len(frames))
                for expected, actual in zip(frames, captured):
                    np.testing.assert_array_equal(actual, expected)
            finally:
                recorder.close()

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
            self.assertEqual(env.samples[-1][4], info['applied_current'])
            self.assertEqual(env.render().shape, (1080, 800, 3))
        finally:
            env.close()

    def test_invalid_initial_state_and_timing_are_rejected(self):
        for kwargs in [{'frame_skip': 0}, {'frame_skip': True}, {'max_steps': 0},
                       {'initial_angle_deg': 50}, {'reset_noise': -.1},
                       {'response_delay': -.1}, {'delay_ramp_rate': 1.}, {'current_limit': 0}]:
            with self.assertRaises(ValueError):
                MotorPendulumEnv(**kwargs)

    def test_response_delay_uses_old_commands_and_resets(self):
        env = MotorPendulumEnv(initial_angle_deg=0, reset_noise=0, response_delay=.09)
        try:
            env.reset(seed=7)
            _, _, _, _, info = env.step([.4])
            self.assertEqual(info['applied_torque'], 0)
            _, _, _, _, info = env.step([-.2])
            self.assertAlmostEqual(info['applied_torque'], .4)
            self.assertAlmostEqual(info['commanded_torque'], -.2)
            _, _, _, _, info = env.step([.1])
            self.assertAlmostEqual(info['applied_torque'], -.2)
            env.reset(seed=7)
            _, _, _, _, info = env.step([0])
            self.assertEqual(info['applied_torque'], 0)
            self.assertEqual(len(env.command_history), 1)
        finally:
            env.close()

    def test_current_cap_applies_to_delayed_commands_at_every_physics_step(self):
        env = MotorPendulumEnv(initial_angle_deg=0, reset_noise=0, response_delay=.09, current_limit=.7)
        try:
            env.reset(seed=7)
            np.testing.assert_allclose(env.model.actuator_forcerange[0], [-.35, .35])
            for action in [100, -100] * 20:
                _, _, terminated, _, info = env.step([action])
                self.assertLessEqual(info['peak_current'], .7 + 1e-12)
                self.assertLessEqual(abs(info['applied_current']), .7 + 1e-12)
                self.assertLessEqual(abs(info['applied_torque']), .35 + 1e-12)
                if terminated:
                    break
        finally:
            env.close()

    def test_delay_ramp_causes_large_oscillation_then_unrecoverable_fall(self):
        env = MotorPendulumEnv(response_delay=.09, delay_ramp_rate=.02, require_unrecoverable=True, max_steps=1200)
        try:
            self.assertAlmostEqual(env.delay_at(9), .09)
            self.assertAlmostEqual(env.delay_at(10), .09)
            self.assertAlmostEqual(env.delay_at(12), .13)
            observation, _ = env.reset(seed=7)
            controller = MotorPDController(env.action_space)
            oscillations, rewards = [], []
            for _ in range(env.max_steps):
                observation, reward, terminated, truncated, info = env.step(controller(observation))
                rewards.append(reward)
                self.assertLessEqual(info['peak_current'], 2 + 1e-12)
                if 2 <= info['elapsed_time'] <= 10:
                    oscillations.append(info['angle_deg'])
                if info['elapsed_time'] <= 10:
                    self.assertFalse(terminated)
                if terminated or truncated:
                    break
            self.assertGreater(np.sqrt(np.mean(np.square(oscillations))), 5)
            self.assertTrue(terminated)
            self.assertTrue(info['unrecoverable'])
            self.assertGreater(abs(info['angle_deg']), 45)
            self.assertGreater(info['elapsed_time'], 10)
            self.assertGreater(info['response_delay'], .09)
            self.assertTrue(all(value == 0 for value in rewards[:-1]))
            self.assertAlmostEqual(rewards[-1], info['first_crossing_time'] - env.dt)
        finally:
            env.close()

    def test_recovery_check_is_physical_and_does_not_change_live_state(self):
        env = MotorPendulumEnv(initial_angle_deg=0, reset_noise=0)
        try:
            env.reset(seed=7)
            env.data.qpos[0], env.data.qvel[0] = np.deg2rad(45.1), .2
            self.assertFalse(env.braking_probe()['unrecoverable'])
            env.data.qpos[0], env.data.qvel[0] = np.deg2rad(50), 2.
            state = (env.data.qpos.copy(), env.data.qvel.copy(), env.data.time)
            result = env.braking_probe()
            self.assertTrue(result['unrecoverable'])
            self.assertLess(result['braking_time'], 1)
            np.testing.assert_array_equal(env.data.qpos, state[0])
            np.testing.assert_array_equal(env.data.qvel, state[1])
            self.assertEqual(env.data.time, state[2])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
