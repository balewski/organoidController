"""Run inside Podman: rl-py -m unittest -v test_linefollower.py."""

import unittest
import numpy as np

from controller import SensorPController
from dashboard import PlotDashboard
from env_wrapper import LineFollowerEnv
from run_demo import measure_plot_duration
from track import Track


class LineFollowerTests(unittest.TestCase):
    def test_each_sensor_only_controls_its_own_motor(self):
        controller = SensorPController()
        center = controller([.5, .5])
        left_dark = controller([.1, .5])
        right_dark = controller([.5, .1])
        self.assertLess(left_dark[0], center[0])
        self.assertEqual(left_dark[1], center[1])
        self.assertEqual(right_dark[0], center[0])
        self.assertLess(right_dark[1], center[1])
        np.testing.assert_allclose(controller([.6, .4]) - center, [.8, -.8])
        np.testing.assert_array_equal(SensorPController(gain=100)([0, 1]), [0, 14])

    def test_optical_model_distinguishes_paint_from_floor(self):
        track = Track()
        self.assertLess(track.reflectance(track.points[0]), .1)
        self.assertGreater(track.reflectance(track.points[0] + [.2, 0]), .9)
        np.testing.assert_allclose(track.points[-1] + track.segments[-1], track.points[0])

    def test_centered_sensors_straddle_straight_line_edges(self):
        track = Track()
        # The top straight runs horizontally from right to left.
        index = len(track.points) // 4
        tangent = track.segments[index] / track.lengths[index]
        normal = np.array([-tangent[1], tangent[0]])
        left = track.reflectance(track.points[index] + .03 * normal)
        right = track.reflectance(track.points[index] - .03 * normal)
        self.assertLess(abs(left - right), .05)

    def test_top_straight_connects_both_bends(self):
        track = Track()
        x, y = track.points.T
        start, end = np.flatnonzero(y == y.max())[[0, -1]]
        self.assertGreater(x[start] - x[end], 1.2)
        self.assertTrue(np.all(y[start:end + 1] == y.max()))
        self.assertTrue(np.all(track.segments[start:end, 0] < 0))
        # Approach and exit are nearly horizontal, with no sharp corners.
        joins = track.segments[[start - 1, end]]
        self.assertTrue(np.all(np.abs(np.arctan2(joins[:, 1], -joins[:, 0])) < np.deg2rad(2)))
        self.assertLess(track.reflectance([0., y.max()]), .1)
        self.assertGreater(track.reflectance([0., y.min()]), .9)

    def test_course_keeps_alternating_turns_off_the_straight(self):
        track = Track()
        following = np.roll(track.segments, -1, axis=0)
        turns = track.segments[:, 0] * following[:, 1] - track.segments[:, 1] * following[:, 0]
        signs = np.where(np.abs(turns) > 1e-10, np.sign(turns), 0)
        sections = signs[signs != np.roll(signs, 1)]
        self.assertEqual(np.count_nonzero(sections > 0), 6)
        self.assertEqual(np.count_nonzero(sections < 0), 5)
        self.assertEqual(np.count_nonzero(sections == 0), 1)
        self.assertGreater(np.mean(signs > 0), .2)
        self.assertGreater(np.mean(signs < 0), .2)

    def test_closed_loop_completion_at_multiple_starts(self):
        controller = SensorPController()
        env = LineFollowerEnv(max_steps=1200)
        try:
            for seed, start in enumerate([0, 75, 150, 250, 375, 500]):
                observation, info = env.reset(seed=seed, options={'start_index': start})
                self.assertEqual(observation.shape, (2,))
                peak = 0.
                for _ in range(env.max_steps):
                    observation, _, terminated, truncated, info = env.step(controller(observation))
                    self.assertTrue(env.observation_space.contains(observation))
                    peak = max(peak, abs(info['cross_track_error']))
                    if terminated or truncated:
                        break
                self.assertTrue(info['success'], (seed, start, info['reason'], info['laps']))
                self.assertLess(peak, .04)
        finally:
            env.close()

    def test_motor_command_and_torque_limits(self):
        env = LineFollowerEnv()
        try:
            env.reset(seed=7)
            _, _, _, _, info = env.step([100, -100])
            np.testing.assert_allclose(info['wheel_commands'], [14, 0])
            self.assertTrue(np.all(np.abs(info['motor_torques']) <= .120001))
        finally:
            env.close()

    def test_lost_line_and_reset(self):
        env = LineFollowerEnv()
        try:
            env.reset(seed=7, options={'lateral_offset': .3})
            for _ in range(10):
                _, _, terminated, _, info = env.step([0, 0])
            self.assertTrue(terminated)
            self.assertEqual(info['reason'], 'line lost')
            env.reset(seed=7)
            self.assertEqual(env.progress, 0)
            self.assertEqual(env.lost_steps, 0)
            self.assertEqual(env.steps, 0)
        finally:
            env.close()

    def test_plot_window_covers_first_lap_then_scrolls(self):
        plant = LineFollowerEnv(laps=2, max_steps=1800)
        controller = SensorPController()
        try:
            duration = measure_plot_duration(plant, controller, 7, {})
            env = PlotDashboard(plant, duration=duration)
            observation, info = env.reset(seed=7)
            while info['laps'] < 1:
                observation, _, terminated, truncated, info = env.step(controller(observation))
                self.assertFalse(terminated or truncated)
            self.assertEqual(info['elapsed_time'], duration)
            # The tracking-error trace reaches the right edge and stays there.
            for _ in range(2):
                frame = env.render()
                self.assertTrue(np.any(np.all(frame[873:931, 779] == (100, 170, 255), axis=1)))
                observation, *_ = env.step(controller(observation))
        finally:
            plant.close()

    def test_dashboard_and_time_limit(self):
        env = PlotDashboard(LineFollowerEnv(max_steps=1), duration=1)
        try:
            self.assertEqual(measure_plot_duration(env.unwrapped, SensorPController(), 7, {}),
                             env.unwrapped.dt)
            env.reset(seed=7)
            _, _, terminated, truncated, _ = env.step([3, 9])
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            frame = env.render()
            self.assertEqual(frame.shape, (960, 800, 3))
            # Right sensor is brighter and right wheel faster at this start.
            self.assertTrue(np.any(np.all(frame[210:315, 677:] == (255, 195, 75), axis=2)))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
