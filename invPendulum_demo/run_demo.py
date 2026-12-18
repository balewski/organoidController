"""Balance a shaft-mounted inverted pendulum by directly commanding motor torque."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from controller import MotorPDController
from dashboard import PlotDashboard
from env_wrapper import DEFAULT_XML, MotorPendulumEnv
from recorder import ExactFrameRecordVideo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', choices=('pd', 'zero', 'random'), default='pd')
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--duration', type=float, default=60., help='Safety time limit; normally stops on unrecoverable fall')
    parser.add_argument('--frame-skip', type=int, default=25, help='Physics steps per control action; 25 = 50 ms')
    parser.add_argument('--initial-angle', type=float, default=8., help='Initial shaft angle from upright, degrees')
    parser.add_argument('--reset-noise', type=float, default=.005, help='Uniform initial noise in rad and rad/s')
    parser.add_argument('--kp', type=float, default=4., help='Angle feedback gain in N m/rad')
    parser.add_argument('--kd', type=float, default=.6, help='Velocity feedback gain in N m s/rad')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--dense-reward', action='store_true')
    parser.add_argument('--response-delay', type=float, default=.09, help='Initial command-response delay in seconds')
    parser.add_argument('--delay-ramp-start', type=float, default=10., help='Start increasing delay at this simulated time')
    parser.add_argument('--delay-ramp-rate', type=float, default=.02, help='Added delay seconds per simulated second')
    parser.add_argument('--current-limit', type=float, help='Hard absolute current cap in A (default: XML, 2 A)')
    parser.add_argument('--torque-constant', type=float, help='Motor torque constant in N m/A (default: XML, 0.5)')
    parser.add_argument('--no-delay', action='store_true', help='Disable delay and its ramp for a stable reference run')
    parser.add_argument('--xml', type=Path, default=DEFAULT_XML)
    parser.add_argument('--video-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'videos')
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error('duration must be positive and finite')
    return args


def main():
    args = parse_args()
    env = MotorPendulumEnv(xml_file=args.xml, frame_skip=args.frame_skip,
                           initial_angle_deg=args.initial_angle, reset_noise=args.reset_noise,
                           terminal_reward_only=not args.dense_reward,
                           response_delay=0. if args.no_delay else args.response_delay,
                           delay_ramp_start=args.delay_ramp_start,
                           delay_ramp_rate=0. if args.no_delay else args.delay_ramp_rate,
                           current_limit=args.current_limit, torque_constant=args.torque_constant,
                           require_unrecoverable=True)
    env.max_steps = max(1, int(np.ceil(args.duration / env.dt)))
    duration = env.max_steps * env.dt
    prefix = f'invPendulum-{args.controller}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output_dir = args.video_dir.expanduser().resolve()
    rows = []

    def sample(info, reward):
        return {'time_s': info['elapsed_time'], 'angle_deg': info['angle_deg'],
                'angular_velocity_rad_s': info['angular_velocity'],
                'commanded_torque_Nm': info['commanded_torque'], 'applied_torque_Nm': info['applied_torque'],
                'commanded_current_A': info['commanded_current'], 'applied_current_A': info['applied_current'],
                'peak_abs_current_A': info['peak_current'], 'mean_current_A': info['mean_current'],
                'response_delay_s': info['response_delay'], 'delay_phase': info['delay_phase'],
                'first_crossing_time_s': info['first_crossing_time'],
                'unrecoverable': info.get('unrecoverable', False),
                'braking_result': info.get('braking_result', 'within angle limit'),
                'braking_time_s': info.get('braking_time', 0.),
                'upright_time_s': info['upright_time'], 'reward': reward}

    try:
        controller = MotorPDController(env.action_space, args.kp, args.kd)
        if args.record:
            env = PlotDashboard(env, duration=min(duration, max(15., args.delay_ramp_start + 5.)))
            env = ExactFrameRecordVideo(env, str(output_dir), episode_trigger=lambda episode: True,
                                        name_prefix=prefix)
        observation, info = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        rows.append(sample(info, 0.))
        print(f'Controller: {args.controller}; control interval: {env.unwrapped.dt:g} s; '
              f'PD gains: kp={args.kp:g}, kd={args.kd:g}')
        print(f'Current cap: +/-{env.unwrapped.current_limit:g} A; '
              f'torque cap: +/-{env.unwrapped.torque_limit:g} N m; '
              f'initial delay: {1000 * env.unwrapped.response_delay:g} ms')
        print(f'Delay ramp: +{1000 * env.unwrapped.delay_ramp_rate:g} ms/s after '
              f'{env.unwrapped.delay_ramp_start:g} s; fall boundary: +/-{env.unwrapped.fall_angle_deg:g} deg')
        while True:
            if args.controller == 'pd':
                action = controller(observation)
            elif args.controller == 'random':
                action = env.action_space.sample()
            else:
                action = np.zeros(1)
            observation, reward, terminated, truncated, info = env.step(action)
            rows.append(sample(info, reward))
            if terminated or truncated:
                break
        print(f"End reason: {info['reason']}")
        print(f"Duration: {info['elapsed_time']:.3f} s; steps: {env.unwrapped.steps}; "
              f"upright time: {info['upright_time']:.3f} s")
        print(f"Final angle: {info['angle_deg']:.4f} deg; terminal reward: {info['terminal_reward']:.3f}")
        print(f"Peak angle: {max(abs(row['angle_deg']) for row in rows):.3f} deg; "
              f"peak motor torque: {max(abs(row['applied_torque_Nm']) for row in rows):.4f} N m")
        print(f"Peak current: {max(row['peak_abs_current_A'] for row in rows):.4f} A; "
              f"final delay: {1000 * info['response_delay']:.1f} ms")
        crossing = 'none' if info['first_crossing_time'] is None else f"{info['first_crossing_time']:.3f} s"
        print(f"First angle-limit crossing: {crossing}")
        print(f"Recovery check: {info['braking_result']} ({info['braking_time']:.3f} s)")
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
        videos = sorted(output_dir.glob(f'{prefix}*.mp4'))
        if not videos:
            raise RuntimeError('Recording finished without creating an MP4')
        for path in videos:
            print(f'Video: {path}')


if __name__ == '__main__':
    main()
