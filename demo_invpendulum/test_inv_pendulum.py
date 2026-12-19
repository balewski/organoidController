"""Verify recovery current, noisy encoder feedback, delay stages and recording."""

import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import mujoco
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

    def test_single_fixed_motor_axis_and_exact_initial_state(self):
        env = MotorPendulumEnv()
        try:
            model = env.model
            self.assertEqual((model.nq, model.nv, model.nu), (1, 1, 1))
            self.assertEqual(model.body('pendulum').parentid[0], 0)
            np.testing.assert_allclose(model.actuator_gear[0], [1, 0, 0, 0, 0, 0])
            observation, info = env.reset(seed=7)
            np.testing.assert_array_equal(observation, [np.deg2rad(10), 0])
            self.assertEqual(info['angular_velocity'], 0)
            pivot = env.data.body('pendulum').xpos.copy()
            for _ in range(10):
                env.step([-.1])
                np.testing.assert_allclose(env.data.body('pendulum').xpos, pivot)
        finally:
            env.close()

    def test_recovery_current_matches_mass_moments_and_restores_from_both_limits(self):
        for skip in [25, 50]:
            for angle in [-15., 15.]:
                env = MotorPendulumEnv(frame_skip=skip, max_steps=round(20 / (skip * .002)),
                                      initial_angle_deg=angle, noise_deg=0, delay_schedule=((0, 0),),
                                      angle_window=1, velocity_estimator='angle_mean')
                try:
                    model = env.model
                    # Sum all rotating geometry mass moments, including the tiny shaft marker.
                    moment = float(model.body('pendulum').mass[0]) * model.body('pendulum').ipos[2]
                    gravity = 9.81 * moment * np.sin(np.deg2rad(15))
                    self.assertAlmostEqual(env.gravity_torque_at_guide, gravity, places=8)
                    expected = 1.1 * (gravity + .005) / .5
                    self.assertAlmostEqual(env.current_limit, expected, places=8)
                    observation, _ = env.reset(seed=7)
                    env.data.ctrl[0] = -np.sign(angle) * env.torque_limit
                    mujoco.mj_forward(env.model, env.data)
                    self.assertLess(np.sign(angle) * env.data.qacc[0], 0)
                    observation, _ = env.reset(seed=7)
                    controller = MotorPDController(env.action_space)
                    for _ in range(env.max_steps):
                        observation, reward, terminated, truncated, info = env.step(controller(observation))
                        self.assertFalse(terminated, (skip, angle))
                        self.assertEqual(reward, 0)
                    self.assertTrue(truncated)
                    self.assertLess(abs(info['angle_deg']), .1)
                    self.assertLess(abs(info['angular_velocity']), .001)
                finally:
                    env.close()

    def test_uniform_noise_onset_bounds_derivative_and_reproducibility(self):
        env = MotorPendulumEnv(initial_angle_deg=0, max_steps=250, velocity_estimator='angle_mean')
        try:
            def trace(seed):
                observation, _ = env.reset(seed=seed)
                values = []
                raw_values, averaged_values = [], []
                angles = [observation[0]]
                previous_average = observation[0]
                for _ in range(200):
                    previous = observation.copy()
                    observation, _, terminated, _, info = env.step([0])
                    self.assertFalse(terminated)
                    raw = (observation[0] - previous[0]) / env.dt
                    raw_values.append(raw)
                    averaged_values.append(observation[1])
                    self.assertAlmostEqual(info['raw_velocity_deg_s'], np.rad2deg(raw))
                    angles.append(observation[0])
                    average = np.mean(angles[-5:])
                    self.assertAlmostEqual(info['smoothed_angle_deg'], np.rad2deg(average))
                    self.assertAlmostEqual(observation[1], (average - previous_average) / env.dt)
                    previous_average = average
                    np.testing.assert_array_equal(env._observation(), observation)
                    if info['elapsed_time'] < 3:
                        self.assertEqual(info['angle_noise_deg'], 0)
                    else:
                        self.assertLessEqual(abs(info['angle_noise_deg']), 2)
                        values.append(info['angle_noise_deg'])
                self.assertLess(np.std(averaged_values[70:]), .25 * np.std(raw_values[70:]))
                return values
            first = trace(7)
            self.assertEqual(first, trace(7))
            self.assertNotEqual(first, trace(8))
            self.assertGreater(max(first), 1.5)
            self.assertLess(min(first), -1.5)
        finally:
            env.close()

    def test_delay_schedule_boundaries_and_old_command_selection(self):
        env = MotorPendulumEnv(noise_deg=0)
        try:
            for time, delay in [(0,.01),(3,.01),(5.998,.01),(6,.05),(11.998,.05),(12,.1),(18,.1),(60,.1)]:
                self.assertEqual(env.delay_at(time), delay)
        finally:
            env.close()
        env = MotorPendulumEnv(initial_angle_deg=0, noise_deg=0, delay_schedule=((0,.09),))
        try:
            env.reset(seed=7)
            for command, expected in [(.2,0),(-.1,.2),(.05,-.1)]:
                _, _, _, _, info = env.step([command])
                self.assertAlmostEqual(info['applied_torque'], expected)
            env.reset(seed=7)
            _, _, _, _, info = env.step([0])
            self.assertEqual(info['applied_torque'], 0)
            self.assertEqual(len(env.command_history), 1)
        finally:
            env.close()

    def test_current_cap_applies_to_delayed_commands_at_every_physics_step(self):
        env = MotorPendulumEnv(initial_angle_deg=0, noise_deg=0, delay_schedule=((0,.09),), current_limit=.5)
        try:
            env.reset(seed=7)
            np.testing.assert_allclose(env.model.actuator_forcerange[0], [-.25, .25])
            for action in [100, -100] * 20:
                _, _, terminated, _, info = env.step([action])
                self.assertLessEqual(info['peak_current'], .5 + 1e-12)
                self.assertLessEqual(abs(info['applied_current']), .5 + 1e-12)
                self.assertLessEqual(abs(info['applied_torque']), .25 + 1e-12)
                if terminated:
                    break
        finally:
            env.close()

    def test_smoothed_scenario_stops_at_true_angle(self):
        env = MotorPendulumEnv()
        try:
            observation, _ = env.reset(seed=7)
            controller = MotorPDController(env.action_space)
            previous_time = 0.
            continued_after_loss = False
            for _ in range(env.max_steps):
                observation, reward, terminated, truncated, info = env.step(controller(observation))
                self.assertLessEqual(info['peak_current'], env.current_limit + 1e-12)
                if terminated or truncated:
                    break
                self.assertLessEqual(abs(info['angle_deg']), 80)
                if info['control_lost']:
                    continued_after_loss = True
                self.assertEqual(reward, 0)
                previous_time = info['elapsed_time']
            self.assertTrue(terminated)
            self.assertGreater(info['elapsed_time'], 6)
            self.assertEqual(info['response_delay'], env.delay_at(info['elapsed_time']))
            self.assertTrue(continued_after_loss)
            self.assertGreater(abs(info['angle_deg']), 80)
            self.assertLess(abs(info['angle_deg']), 81)
            self.assertLess(info['control_loss_time'], info['elapsed_time'])
            self.assertLessEqual(info['elapsed_time'] - previous_time, env.dt + 1e-12)
            self.assertAlmostEqual(reward, info['control_loss_time'] - .002)
            with self.assertRaises(RuntimeError):
                env.step([0])
        finally:
            env.close()

    def test_noisy_measurement_alone_does_not_terminate_physics(self):
        env = MotorPendulumEnv(initial_angle_deg=0, noise_deg=1000, noise_start=0)
        try:
            observation, _ = env.reset(seed=7)
            self.assertGreater(abs(np.rad2deg(observation[0])), 80)
            _, _, terminated, _, info = env.step([0])
            self.assertFalse(terminated)
            self.assertEqual(info['angle_deg'], 0)
        finally:
            env.close()

    def test_causal_angle_average_startup_window_eviction_and_reset(self):
        env = MotorPendulumEnv(noise_deg=0, initial_angle_deg=0, velocity_estimator='angle_mean')
        try:
            def estimate(sequence):
                env.reset(seed=7)
                measured = [0.]
                previous_average = 0.
                velocities = []
                for index, angle in enumerate(sequence):
                    interval = .02 if index == len(sequence) - 1 else .05
                    env.data.qpos[0] = angle
                    env._sample_encoder(interval)
                    measured.append(angle)
                    average = np.mean(measured[-5:])
                    self.assertAlmostEqual(env.smoothed_angle, average)
                    self.assertAlmostEqual(env._observation()[1], (average - previous_average) / interval)
                    previous_average = average
                    velocities.append(env._observation()[1])
                return velocities
            prefix = [.1, .25, -.15, .3, -.2, .1]
            first = estimate(prefix + [10., 20.])
            second = estimate(prefix + [-10., -20.])
            # Arbitrarily different future measurements cannot change an earlier estimate.
            np.testing.assert_array_equal(first[:len(prefix)], second[:len(prefix)])
            env.reset(seed=7)
            self.assertEqual(list(env.angle_history), [0.])
            self.assertEqual(env._observation()[1], 0)
            env.data.qpos[0] = -.05
            env._sample_encoder(.05)
            self.assertAlmostEqual(env._observation()[1], -.5)
        finally:
            env.close()

    def test_quadratic_endpoint_velocity_is_exact_for_acceleration_and_irregular_last_step(self):
        env = MotorPendulumEnv(noise_deg=0, initial_angle_deg=0)
        try:
            observation, _ = env.reset(seed=7)
            self.assertEqual(observation[1], 0)
            time = 0.
            for index, interval in enumerate([.05] * 8 + [.018]):
                time += interval
                env.data.qpos[0] = .2 * time + .3 * time**2
                env._sample_encoder(interval)
                if index >= 1:
                    self.assertAlmostEqual(env._observation()[1], .2 + .6 * time, places=10)
                    self.assertAlmostEqual(env.smoothed_angle, env.data.qpos[0], places=10)
            env.reset(seed=7)
            self.assertEqual(list(env.angle_times), [0.])
            self.assertEqual(env._observation()[1], 0)
        finally:
            env.close()

    def test_quadratic_uses_only_current_and_previous_angles(self):
        env = MotorPendulumEnv(noise_deg=0, initial_angle_deg=0)
        try:
            def estimate(sequence):
                env.reset(seed=7)
                angles, velocities = [0.], []
                for angle in sequence:
                    env.data.qpos[0] = angle
                    env._sample_encoder(.05)
                    angles.append(angle)
                    if len(angles) >= 5:
                        # Independent endpoint derivative coefficients, oldest to newest.
                        expected = np.dot([26, -27, -40, -13, 54], angles[-5:]) / (70 * .05)
                        self.assertAlmostEqual(env._observation()[1], expected, places=10)
                    velocities.append(env._observation()[1])
                return velocities
            prefix = [.1, .25, -.15, .3, -.2, .1]
            np.testing.assert_array_equal(estimate(prefix + [10., 20.])[:len(prefix)],
                                          estimate(prefix + [-10., -20.])[:len(prefix)])
        finally:
            env.close()

    def test_gravity_fall_stops_at_physics_resolution_for_both_directions(self):
        for angle in [-5, 5]:
            env = MotorPendulumEnv(initial_angle_deg=angle)
            try:
                env.reset(seed=7)
                for _ in range(100):
                    _, reward, terminated, _, info = env.step([0])
                    if terminated:
                        break
                    self.assertEqual(reward, 0)
                self.assertTrue(terminated)
                self.assertGreater(abs(info['angle_deg']), 80)
                self.assertLess(abs(info['angle_deg']), 81)
                self.assertAlmostEqual(reward, info['control_loss_time'] - .002)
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

    def test_dashboard_guides_and_upright_dashes(self):
        env = PlotDashboard(MotorPendulumEnv(), duration=18)
        try:
            observation, _ = env.reset(seed=7)
            base = env.unwrapped
            pivot = base.model.body('pendulum').pos
            guide = base.data.site('limit_plus').xpos.copy()
            self.assertAlmostEqual(np.rad2deg(np.arctan2(guide[0]-pivot[0], guide[2]-pivot[2])),15)
            for i in range(10):
                self.assertEqual(base.model.site(f'upright_{i}').pos[0],0)
            _, _, _, _, info = env.step(MotorPDController(env.action_space)(observation))
            np.testing.assert_allclose(base.data.site('limit_plus').xpos, guide)
            self.assertEqual(env.samples[-1][4], info['applied_current'])
            self.assertEqual(env.samples[-1][6], info['input_angle_deg'])
            self.assertEqual(env.render().shape, (1080, 1080, 3))
        finally:
            env.close()

    def test_trajectory_tracks_applied_current_and_resets(self):
        env = PlotDashboard(MotorPendulumEnv(delay_schedule=((0., .05),)), duration=1)

        def marker(frame):
            # Exclude the legend and bottom time series.
            y, x = np.where(np.all(frame[200:430, -275:] == (255, 195, 75), axis=2))
            self.assertGreater(len(x), 0)
            return x.mean(), y.mean()

        try:
            env.reset(seed=7)
            initial = env.render()
            x0, y0 = marker(initial)
            env.step([-env.unwrapped.torque_limit])
            x1, y1 = marker(env.render())
            self.assertGreater(x1, x0)  # Positive angle has increased under gravity.
            self.assertAlmostEqual(y1, y0)  # Command is still delayed.
            env.step([0.])
            frame = env.render()
            self.assertGreater(marker(frame)[1], y0)  # Negative current plots below zero.
            self.assertTrue(np.any(np.all(frame[200:430, -275:] == (65, 215, 180), axis=2)))
            env.reset(seed=7)
            np.testing.assert_array_equal(env.render()[200:430, -275:], initial[200:430, -275:])
        finally:
            env.close()

    def test_phase_space_tracks_true_state_despite_encoder_noise(self):
        env = PlotDashboard(MotorPendulumEnv(noise_start=0.), duration=1)
        try:
            env.reset(seed=7)
            initial = env.render()[148:501, :276]
            _, _, _, _, info = env.step([0.])
            frame = env.render()
            ys, xs = np.where(np.all(frame[200:430, :276] == (255, 195, 75), axis=2))
            # First free step stays within the initial +/-16 deg, +/-30 deg/s axes.
            self.assertAlmostEqual(xs.mean(), 163 + 94 * info['angle_deg'] / 16, delta=1)
            self.assertAlmostEqual(ys.mean() + 200, 316 - 94 * np.rad2deg(info['angular_velocity']) / 30,
                                   delta=1)
            self.assertTrue(np.any(np.all(frame[200:430, :276] == (65, 215, 180), axis=2)))
            env.reset(seed=7)
            np.testing.assert_array_equal(env.render()[148:501, :276], initial)
        finally:
            env.close()

    def test_invalid_configuration_is_rejected(self):
        for kwargs in [{'frame_skip':0},{'frame_skip':True},{'max_steps':0},
                       {'initial_angle_deg':80},{'noise_deg':-1},{'noise_start':-1},
                       {'delay_schedule':((0,0),(6,-.1))},{'delay_schedule':((6,.1),)},
                       {'current_limit':0},{'torque_constant':0},{'recovery_margin':1},
                       {'angle_window':0},{'angle_window':True},{'angle_window':1.5},
                       {'angle_window':2},{'velocity_estimator':'centered'}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MotorPendulumEnv(**kwargs)


if __name__ == '__main__':
    unittest.main()
