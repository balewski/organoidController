"""Headless cart-pole experiment: random/PD actions and optional MP4 recording."""

import argparse
from datetime import datetime
from pathlib import Path

from gymnasium.wrappers import RecordVideo
import numpy as np

from env_wrapper import CartPoleEnv, DEFAULT_XML
from dashboard import PlotDashboard


DEFAULT_PD_GAINS = (0.36, 150.7, 3.17, 56.47)


def pd_action(observation, action_space, gains=DEFAULT_PD_GAINS):
    """PD feedback on both cart and pole, returning a saturated force in N.

    Observation order: [x, theta, x_dot, theta_dot]. The positive feedback
    signs are intentional for this inverted-pendulum plant.
    These gains assume the supplied XML, including actuator gear=1.
    They intentionally give weak control: seed 7 falls around 15 seconds.
    """
    x, theta, x_dot, theta_dot = observation
    force = np.dot(gains, [x, theta, x_dot, theta_dot])
    return np.clip(np.array([force], dtype=action_space.dtype),
                   action_space.low, action_space.high)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("random", "pd"), default="pd")
    parser.add_argument("--record", action="store_true", help="Save an MP4 with RecordVideo")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--frame-skip", type=int, help="Physics steps per action (default 25)")
    timing.add_argument("--control-dt", type=float, help="Control interval in seconds, e.g. 0.05 or 0.1")
    parser.add_argument("--max-steps", type=int, default=400, help="Episode time limit (default 400)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset-noise", type=float, default=0.03)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--video-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "videos",
                        help="Output directory (default: shared videos/ beside the demo directories)")
    parser.add_argument("--dense-reward", action="store_true", help="Use Gymnasium's per-step reward")
    parser.add_argument("--pd-gains", type=float, nargs=4, default=DEFAULT_PD_GAINS,
                        metavar=("K_X", "K_THETA", "K_V", "K_OMEGA"))
    args = parser.parse_args()
    if not np.isfinite(args.pd_gains).all():
        parser.error("PD gains must be finite")
    return args


def main():
    args = parse_args()
    env = CartPoleEnv(
        xml_file=args.xml,
        frame_skip=args.frame_skip,
        control_dt=args.control_dt,
        max_episode_steps=args.max_steps,
        render_mode="rgb_array",
        terminal_reward_only=not args.dense_reward,
        reset_noise_scale=args.reset_noise,
    )
    dt = env.control_dt
    prefix = f"cartpole-{args.controller}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    video_dir = args.video_dir.expanduser().resolve()
    try:
        if args.record:
            env = PlotDashboard(env, duration=args.max_steps * dt)
            env = RecordVideo(env, str(video_dir), episode_trigger=lambda episode: True,
                              name_prefix=prefix, fps=max(1, round(1 / dt)))
        observation, info = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        max_angle = abs(observation[1])
        max_position = abs(observation[0])
        total_reward = 0.0
        print(f"Controller: {args.controller}; control interval: {dt:.3f} s; "
              f"frame_skip: {env.unwrapped.frame_skip}")
        print(f"Fall boundaries: +/-{env.get_wrapper_attr('fall_angle_deg'):g} degrees")
        while True:
            action = (pd_action(observation, env.action_space, args.pd_gains)
                      if args.controller == "pd" else env.action_space.sample())
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            max_angle = max(max_angle, abs(observation[1]))
            max_position = max(max_position, abs(observation[0]))
            if terminated or truncated:
                break
        print(f"Episode duration: {info['elapsed_time']:.3f} s (simulated)")
        print(f"Upright duration: {info['upright_time']:.3f} s")
        print(f"Total steps: {info['episode_steps']}")
        print(f"Final terminal reward: {info['terminal_reward']:.3f}")
        print(f"Total reward: {total_reward:.3f}")
        print(f"End reason: {'pole fell / unhealthy state' if terminated else 'time limit (balanced)'}")
        print(f"Peak |pole angle|: {max_angle:.5f} rad; peak |cart position|: {max_position:.5f} m")
    finally:
        env.close()  # Flush RecordVideo/FFmpeg on completion or interruption.
    if args.record:
        videos = sorted(video_dir.glob(f"{prefix}*.mp4"))
        if not videos:
            raise RuntimeError("Recording completed but no MP4 was produced")
        for video in videos:
            print(f"Video: {video}")


if __name__ == "__main__":
    main()
