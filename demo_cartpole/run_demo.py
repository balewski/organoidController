"""Noisy, delayed cart-pole experiment with live telemetry and MP4/CSV output."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import numpy as np

from env_wrapper import CartPoleEnv, DEFAULT_XML
from dashboard import PlotDashboard
from recorder import ExactFrameRecordVideo

# Full-state PD feedback, designed around the upright plant and checked with
# the noisy quadratic velocity estimate. Positive gains are intentional.
DEFAULT_PD_GAINS = (26.543, 625.755, 53.766, 274.361)


def pd_action(observation, action_space, gains=DEFAULT_PD_GAINS):
    """Saturated cart force from [x, measured theta, x_dot, estimated theta_dot]."""
    return np.clip(np.array([np.dot(gains, observation)], dtype=action_space.dtype),
                   action_space.low, action_space.high)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', choices=('random','pd','zero'), default='pd')
    parser.add_argument('--record', action='store_true')
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--frame-skip', type=int, help='Physics steps per control action; default 25')
    timing.add_argument('--control-dt', type=float, help='Control interval in seconds, e.g. 0.05')
    parser.add_argument('--max-steps', type=int, default=1200, help='Safety limit; default 60 s at 50 ms')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--initial-angle', type=float, default=10., help='Initial pole angle, degrees')
    parser.add_argument('--reset-noise', type=float, default=0., help='Optional initial state perturbation in SI units')
    parser.add_argument('--noise-deg', type=float, default=2., help='Uniform pole-angle measurement error bound')
    parser.add_argument('--noise-start', type=float, default=3.)
    parser.add_argument('--force-limit', type=float, help='Override drive-force cap in N; default XML limit 100 N')
    parser.add_argument('--angle-window', type=int, default=5)
    parser.add_argument('--velocity-estimator', choices=('quadratic','angle_mean'), default='quadratic')
    parser.add_argument('--no-delay', action='store_true', help='Disable 10/50/100 ms delay stages at 0/6/12 seconds')
    parser.add_argument('--xml', type=Path, default=DEFAULT_XML)
    parser.add_argument('--video-dir', type=Path, default=Path(__file__).resolve().parents[1]/'videos')
    parser.add_argument('--dense-reward', action='store_true')
    parser.add_argument('--pd-gains', type=float, nargs=4, default=DEFAULT_PD_GAINS,
                        metavar=('K_X','K_THETA','K_V','K_OMEGA'))
    args = parser.parse_args()
    if not np.isfinite(args.pd_gains).all(): parser.error('PD gains must be finite')
    return args


def main():
    args = parse_args()
    plant = CartPoleEnv(xml_file=args.xml, frame_skip=args.frame_skip, control_dt=args.control_dt,
                       max_episode_steps=args.max_steps, terminal_reward_only=not args.dense_reward,
                       reset_noise_scale=args.reset_noise, initial_angle_deg=args.initial_angle,
                       noise_deg=args.noise_deg, noise_start=args.noise_start,
                       angle_window=args.angle_window, velocity_estimator=args.velocity_estimator,
                       delay_schedule=((0.,0.),) if args.no_delay else ((0.,.01),(6.,.05),(12.,.1)),
                       force_limit=args.force_limit)
    env = plant
    prefix = f'cartpole-{args.controller}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output_dir = args.video_dir.expanduser().resolve()
    rows = []

    def choose_action(observation):
        return (pd_action(observation,env.action_space,args.pd_gains) if args.controller=='pd' else
                env.action_space.sample() if args.controller=='random' else np.zeros(1))

    def sample(info,reward):
        return {'time_s':info['elapsed_time'], 'cart_position_m':info['cart_position'],
                'cart_velocity_m_s':info['cart_velocity'], 'angle_deg':info['angle_deg'],
                'angular_velocity_rad_s':info['angular_velocity'], 'input_angle_deg':info['input_angle_deg'],
                'input_velocity_deg_s':info['input_velocity_deg_s'], 'raw_velocity_deg_s':info['raw_velocity_deg_s'],
                'smoothed_angle_deg':info['smoothed_angle_deg'], 'velocity_estimator':plant.velocity_estimator,
                'angle_noise_deg':info['angle_noise_deg'], 'noise_amplitude_deg':info['noise_amplitude_deg'],
                'commanded_force_N':info['commanded_force'], 'applied_force_N':info['applied_force'],
                'peak_abs_force_N':info['peak_force'], 'mean_force_N':info['mean_force'],
                'force_limit_N':plant.force_limit, 'response_delay_s':info['response_delay'],
                'rail_margin_m':info['rail_margin'], 'minimum_rail_margin_m':info['minimum_rail_margin'],
                'rail_limit_active':info['rail_limit_active'], 'rail_limit_ever_active':info['rail_limit_ever_active'],
                'control_lost':info['control_lost'], 'control_loss_time_s':info['control_loss_time'],
                'upright_time_s':info['upright_time'], 'reward':reward}
    try:
        print(f'Controller: {args.controller}; gains: {args.pd_gains}; control interval: {plant.dt:g} s')
        print(f'Initial state: pole {args.initial_angle:+g} deg; cart centered; speeds zero (reset perturbation {args.reset_noise:g})')
        print(f'Pole noise: uniform +/-{args.noise_deg:g} deg from {args.noise_start:g} s; '
              f'velocity: causal {args.velocity_estimator} from {args.angle_window} angles')
        print('Delay schedule (time s, delay ms): '+', '.join(f'({t:g}, {1000*d:g})' for t,d in plant.delay_schedule))
        print(f'Force cap: +/-{plant.force_limit:g} N; loss marker: +/-{plant.loss_angle_deg:g} deg; stop: +/-{plant.fall_angle_deg:g} deg')
        print(f'Cart travel range: {plant.track_min:g} to {plant.track_max:g} m')
        if args.record:
            observation,info=plant.reset(seed=args.seed)
            plant.action_space.seed(args.seed)
            while True:
                observation,_,terminated,truncated,info=plant.step(choose_action(observation))
                if terminated or truncated:break
            print(f"Fixed plot range: 0 to {info['elapsed_time']:.3f} s")
            env=PlotDashboard(plant,duration=info['elapsed_time'])
            env=ExactFrameRecordVideo(env,str(output_dir),episode_trigger=lambda episode:True,name_prefix=prefix)
        observation,info=env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        rows.append(sample(info,0.))
        while True:
            observation,reward,terminated,truncated,info=env.step(choose_action(observation))
            rows.append(sample(info,reward))
            if terminated or truncated:break
        print(f"End reason: {info['reason']}")
        if info['control_loss_time'] is not None:
            print(f"Control loss: {info['control_loss_time']:.3f} s; continued {info['elapsed_time']-info['control_loss_time']:.3f} s")
        print(f"Duration: {info['elapsed_time']:.3f} s; steps: {info['episode_steps']}; "
              f"final angle: {info['angle_deg']:.4f} deg; terminal reward: {info['terminal_reward']:.3f}")
        print(f"Peak force: {max(row['peak_abs_force_N'] for row in rows):.3f} N; "
              f"peak cart displacement: {max(abs(row['cart_position_m']) for row in rows):.3f} m")
        print(f"Closest approach to a rail end: {info['minimum_rail_margin']:.3f} m; "
              f"rail-end constraint ever active: {info['rail_limit_ever_active']}")
    finally:
        env.close()
        if rows:
            output_dir.mkdir(parents=True,exist_ok=True)
            path=output_dir/f'{prefix}.csv'
            with path.open('w',newline='') as output:
                writer=csv.DictWriter(output,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
            print(f'Trace: {path}')
    if args.record:
        videos=sorted(output_dir.glob(f'{prefix}*.mp4'))
        if not videos:raise RuntimeError('No MP4 was produced')
        for video in videos:print(f'Video: {video}')


if __name__=='__main__':
    main()
