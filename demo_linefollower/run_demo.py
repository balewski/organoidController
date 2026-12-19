"""Run the two-sensor line follower with same-side P motor control."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from controller import SensorPController
from dashboard import PlotDashboard
from env_wrapper import LineFollowerEnv
from recorder import ExactFrameRecordVideo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--duration', type=float, default=60., help='Maximum simulated seconds')
    parser.add_argument('--laps', type=float, default=1., help='Stop after this many complete circuits')
    parser.add_argument('--base-speed', type=float, default=6., help='Feedforward wheel velocity in rad/s')
    parser.add_argument('--kp', type=float, default=8., help='Same-side optical P gain, rad/s per reflectance unit')
    parser.add_argument('--target', type=float, default=.5, help='Desired reflectance at each sensor')
    parser.add_argument('--sensor-noise', type=float, default=.005)
    parser.add_argument('--line-width', type=float, default=.06, help='Painted width in meters')
    parser.add_argument('--frame-skip', type=int, default=25)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--start-index', type=int, default=0, help='Starting point on the 600-segment track')
    parser.add_argument('--lateral-offset', type=float, default=0., help='Initial position error in meters')
    parser.add_argument('--heading-offset', type=float, default=0., help='Initial heading error in degrees')
    parser.add_argument('--video-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'videos')
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0 or args.frame_skip < 1:
        parser.error('Duration and frame skip must be positive')
    if not np.isfinite([args.lateral_offset, args.heading_offset]).all():
        parser.error('Initial offsets must be finite')
    return args


def measure_plot_duration(env, controller, seed, options):
    """Measure one lap without rendering, or the shorter run if it ends early."""
    observation, _ = env.reset(seed=seed, options=options)
    while True:
        observation, _, terminated, truncated, info = env.step(controller(observation))
        if info['laps'] >= 1 or terminated or truncated:
            return info['elapsed_time']


def main():
    args = parse_args()
    controller = SensorPController(args.base_speed, args.kp, args.target)
    # The XML physics step is 2 ms; use the loaded model dt for the final limit.
    env = LineFollowerEnv(frame_skip=args.frame_skip, laps=args.laps, sensor_noise=args.sensor_noise,
                          line_width=args.line_width)
    env.max_steps = max(1, int(np.ceil(args.duration / env.dt)))
    output_dir = args.video_dir.expanduser().resolve()
    prefix = f'linefollower-{datetime.now():%Y%m%d-%H%M%S-%f}'
    rows = []

    def row(observation, info):
        return {'time_s': info['elapsed_time'], 'left_reflectance': observation[0],
                'right_reflectance': observation[1], 'left_command_rad_s': info['wheel_commands'][0],
                'right_command_rad_s': info['wheel_commands'][1], 'left_speed_rad_s': info['wheel_speeds'][0],
                'right_speed_rad_s': info['wheel_speeds'][1], 'left_torque_Nm': info['motor_torques'][0],
                'right_torque_Nm': info['motor_torques'][1], 'x_m': info['robot_xy'][0],
                'y_m': info['robot_xy'][1], 'cross_track_error_m': info['cross_track_error'], 'laps': info['laps']}

    options = {'start_index': args.start_index, 'lateral_offset': args.lateral_offset,
               'heading_offset': np.deg2rad(args.heading_offset)}
    try:
        if args.record:
            # The P controller has no state. Reset the plant and noise seed below.
            plot_duration = measure_plot_duration(env, controller, args.seed, options)
            print(f'Plot time window: {plot_duration:g} s')
            env = PlotDashboard(env, duration=plot_duration)
            env = ExactFrameRecordVideo(env, str(output_dir), episode_trigger=lambda episode: True,
                                        name_prefix=prefix)
        observation, info = env.reset(seed=args.seed, options=options)
        rows.append(row(observation, info))
        print(f'P controller: base={args.base_speed:g} rad/s, kp={args.kp:g}; '
              f'control interval={env.unwrapped.dt:g} s')
        while True:
            observation, _, terminated, truncated, info = env.step(controller(observation))
            rows.append(row(observation, info))
            if terminated or truncated:
                break
        errors = np.array([item['cross_track_error_m'] for item in rows])
        print(f"End reason: {info['reason']}")
        print(f"Duration: {info['elapsed_time']:.2f} s; steps: {env.unwrapped.steps}; laps: {info['laps']:.3f}")
        print(f'RMS tracking error: {100 * np.sqrt(np.mean(errors**2)):.2f} cm; '
              f'peak: {100 * np.max(np.abs(errors)):.2f} cm')
    finally:
        env.close()
        if rows:
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / f'{prefix}.csv'
            with path.open('w', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f'Trace: {path}')
    if args.record:
        for path in sorted(output_dir.glob(f'{prefix}*.mp4')):
            print(f'Video: {path}')


if __name__ == '__main__':
    main()
