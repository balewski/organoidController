"""Motor pendulum with noisy angle feedback and a stepped response-delay profile."""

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
    parser.add_argument('--duration', type=float, default=60., help='Safety time limit; stop earlier beyond +/-80 degrees')
    parser.add_argument('--frame-skip', type=int, default=25, help='Physics steps per control action; 25 = 50 ms')
    parser.add_argument('--initial-angle', type=float, default=10., help='Initial shaft angle in degrees; initial speed is zero')
    parser.add_argument('--kp', type=float, default=3., help='Angle feedback gain in N m/rad')
    parser.add_argument('--kd', type=float, default=.3, help='Derived-velocity feedback gain in N m s/rad')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--dense-reward', action='store_true')
    parser.add_argument('--noise-deg', type=float, default=2., help='Uniform angle noise bound, degrees; enabled at noise-start')
    parser.add_argument('--noise-start', type=float, default=3., help='Noise onset in simulated seconds')
    parser.add_argument('--angle-window', type=int, default=5, help='Number of current/past angle samples used to estimate velocity')
    parser.add_argument('--velocity-estimator', choices=('quadratic', 'angle_mean'), default='quadratic',
                        help='Quadratic endpoint derivative or backward difference of trailing angle means')
    parser.add_argument('--current-limit', type=float, help='Override computed recovery current cap, A')
    parser.add_argument('--torque-constant', type=float, help='Motor torque constant in N m/A (XML default 0.5)')
    parser.add_argument('--recovery-margin', type=float, default=1.1, help='Factor above gravity-plus-friction current at 15 degrees')
    parser.add_argument('--no-delay', action='store_true', help='Disable the 10/50/100 ms delay schedule')
    parser.add_argument('--xml', type=Path, default=DEFAULT_XML)
    parser.add_argument('--video-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'videos')
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error('duration must be positive and finite')
    return args


def main():
    args = parse_args()
    env = MotorPendulumEnv(xml_file=args.xml, frame_skip=args.frame_skip,
                           initial_angle_deg=args.initial_angle, terminal_reward_only=not args.dense_reward,
                           noise_deg=args.noise_deg, noise_start=args.noise_start,
                           delay_schedule=((0., 0.),) if args.no_delay else ((0., .01), (6., .05), (12., .1)),
                           current_limit=args.current_limit, torque_constant=args.torque_constant,
                           recovery_margin=args.recovery_margin, angle_window=args.angle_window,
                           velocity_estimator=args.velocity_estimator)
    env.max_steps = max(1, int(np.ceil(args.duration / env.dt)))
    prefix = f'invPendulum-{args.controller}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output_dir = args.video_dir.expanduser().resolve()
    rows = []

    def sample(info, reward):
        return {'time_s': info['elapsed_time'], 'angle_deg': info['angle_deg'],
                'angular_velocity_rad_s': info['angular_velocity'],
                'input_angle_deg': info['input_angle_deg'], 'input_velocity_deg_s': info['input_velocity_deg_s'],
                'raw_velocity_deg_s': info['raw_velocity_deg_s'],
                'smoothed_angle_deg': info['smoothed_angle_deg'],
                'velocity_estimator': env.unwrapped.velocity_estimator,
                'angle_noise_deg': info['angle_noise_deg'], 'noise_amplitude_deg': info['noise_amplitude_deg'],
                'commanded_torque_Nm': info['commanded_torque'], 'applied_torque_Nm': info['applied_torque'],
                'commanded_current_A': info['commanded_current'], 'applied_current_A': info['applied_current'],
                'peak_abs_current_A': info['peak_current'], 'mean_current_A': info['mean_current'],
                'current_limit_A': env.unwrapped.current_limit,
                'control_lost': info['control_lost'], 'control_loss_time_s': info['control_loss_time'],
                'response_delay_s': info['response_delay'],
                'upright_time_s': info['upright_time'], 'reward': reward}

    try:
        controller = MotorPDController(env.action_space, args.kp, args.kd)
        print(f'Recovery at +/-{env.guide_angle_deg:g} deg, zero speed: gravity torque '
              f'{env.gravity_torque_at_guide:.6f} N m; gravity + friction current '
              f'{env.breakaway_current:.6f} A; with {100 * (env.recovery_margin - 1):g}% reserve '
              f'{env.calculated_current_limit:.6f} A')
        print(f'Applied current cap: +/-{env.current_limit:.6f} A; torque cap: +/-{env.torque_limit:.6f} N m')
        print(f'Initial state: {args.initial_angle:+g} deg, 0 deg/s; control interval: {env.dt:g} s')
        print(f'Angle noise: uniform +/-{args.noise_deg:g} deg from t={args.noise_start:g} s; '
              f'velocity estimator: {env.velocity_estimator}, using {env.angle_window} angle samples '
              '(current and past samples only)')
        print('Delay schedule (time s, delay ms): ' + ', '.join(f'({t:g}, {1000*d:g})' for t, d in env.delay_schedule))
        print(f'Stop when true angle exceeds +/-{env.fall_angle_deg:g} deg')
        def choose_action(observation):
            return (controller(observation) if args.controller == 'pd' else
                    env.action_space.sample() if args.controller == 'random' else np.zeros(1))

        if args.record:
            # A physics-only pass determines the fixed video-axis endpoint.
            # Reset the complete plant, noise RNG and action RNG afterward;
            # no preview samples are supplied to the controller or estimator.
            observation, info = env.reset(seed=args.seed)
            env.action_space.seed(args.seed)
            while True:
                observation, _, terminated, truncated, info = env.step(choose_action(observation))
                if terminated or truncated:
                    break
            plot_duration = info['elapsed_time']
            print(f'Fixed plot time range: 0 to {plot_duration:.3f} s')
            controller = MotorPDController(env.action_space, args.kp, args.kd)
            env = PlotDashboard(env, duration=plot_duration)
            env = ExactFrameRecordVideo(env, str(output_dir), episode_trigger=lambda episode: True, name_prefix=prefix)
        observation, info = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        rows.append(sample(info, 0.))
        while True:
            action = choose_action(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            rows.append(sample(info, reward))
            if terminated or truncated:
                break
        print(f"End reason: {info['reason']}")
        if info['control_loss_time'] is not None:
            print(f"Control loss (+/-{env.unwrapped.loss_angle_deg:g} deg): {info['control_loss_time']:.3f} s; "
                  f"continued for {info['elapsed_time'] - info['control_loss_time']:.3f} s")
        print(f"Duration: {info['elapsed_time']:.3f} s; steps: {env.unwrapped.steps}; "
              f"final true angle: {info['angle_deg']:.4f} deg; terminal reward: {info['terminal_reward']:.3f}")
        print(f"Peak current: {max(row['peak_abs_current_A'] for row in rows):.6f} A; "
              f"final delay: {1000 * info['response_delay']:.1f} ms")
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
