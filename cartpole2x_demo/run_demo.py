"""Headless double-pendulum cart with a passive upper hinge and MP4 dashboard."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from env_wrapper import DoubleCartPoleEnv, DEFAULT_XML, absolute_angles
from dashboard import PlotDashboard
from controllers import BalanceController, ScheduledFallController
from recorder import ExactFrameRecordVideo


DEFAULT_PD_GAINS = (0.36, 150.7, 0.0, 3.17, 56.47, 0.0)


def pd_action(observation, action_space, gains=DEFAULT_PD_GAINS):
    """Cart-only force feedback; neither hinge receives an actuator torque.

    Observations: [x, theta1, theta2_relative, x_dot, omega1, omega2_relative].
    Defaults retain the single-pole controller and ignore the upper link.
    They are an experimental baseline, not a stabilizing double-pole controller.
    """
    force = np.dot(gains, observation)
    return np.clip(np.array([force], dtype=action_space.dtype),
                   action_space.low, action_space.high)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("balance", "random", "pd", "zero"), default="balance")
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
    parser.add_argument("--fall-at", type=float, default=5.0, help="Disable feedback and push the cart at this simulated time")
    parser.add_argument("--fall-force", type=float, default=100.0, help="Cart push in N, clipped by actuator limits")
    parser.add_argument("--push-duration", type=float, default=.3, help="Duration of the cart push in seconds")
    parser.add_argument("--post-fall", type=float, default=.5, help="Seconds to trace after the first angular-limit crossing")
    parser.add_argument("--no-fall", action="store_true", help="Keep the selected controller active; omit the scheduled push")
    parser.add_argument("--pd-gains", type=float, nargs=6, default=DEFAULT_PD_GAINS,
                        metavar=("K_X", "K_THETA1", "K_THETA2_REL", "K_V", "K_OMEGA1", "K_OMEGA2_REL"))
    args = parser.parse_args()
    if not np.isfinite(args.pd_gains).all():
        parser.error("PD gains must be finite")
    for name in ("fall_at", "push_duration", "post_fall"):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0:
            parser.error(f"{name} must be finite and nonnegative")
    if not np.isfinite(args.fall_force):
        parser.error("fall-force must be finite")
    return args


def main():
    args = parse_args()
    env = DoubleCartPoleEnv(
        xml_file=args.xml,
        frame_skip=args.frame_skip,
        control_dt=args.control_dt,
        max_episode_steps=args.max_steps,
        render_mode="rgb_array",
        terminal_reward_only=not args.dense_reward,
        reset_noise_scale=args.reset_noise,
        post_fall_seconds=args.post_fall,
    )
    plant = env
    dt = env.control_dt
    prefix = f"cartpole2x-{args.controller}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    video_dir = args.video_dir.expanduser().resolve()
    trace_rows = []
    try:
        if not args.no_fall:
            for name in ("fall_at", "push_duration"):
                ratio = getattr(args, name) / dt
                if not np.isclose(ratio, round(ratio), atol=1e-8, rtol=0):
                    raise ValueError(f"{name} must be a multiple of the control timestep")
        if args.controller == "balance":
            feedback = BalanceController(env)
        elif args.controller == "pd":
            feedback = lambda obs: pd_action(obs, env.action_space, args.pd_gains)
        elif args.controller == "random":
            feedback = lambda obs: env.action_space.sample()
        else:
            feedback = lambda obs: np.zeros(1, dtype=env.action_space.dtype)
        schedule = ScheduledFallController(feedback, env.action_space,
                                           fall_at=None if args.no_fall else args.fall_at,
                                           push_duration=args.push_duration, fall_force=args.fall_force)
        if args.record:
            plot_duration = args.max_steps * dt if args.no_fall else min(args.max_steps * dt, args.fall_at + 2)
            env = PlotDashboard(env, duration=plot_duration,
                                disturbance_time=None if args.no_fall else args.fall_at)
            env = ExactFrameRecordVideo(env, str(video_dir), episode_trigger=lambda episode: True,
                              name_prefix=prefix, fps=max(1, round(1 / dt)))
        observation, info = env.reset(seed=args.seed)
        env.action_space.seed(args.seed)
        max_angles = np.abs(absolute_angles(observation))
        max_position = abs(observation[0])
        total_reward = 0.0
        elapsed = 0.0
        trace_rows.append({"time_s": 0.0, "phase": "BALANCING", "cart_x_m": observation[0],
                           "lower_angle_deg": np.rad2deg(observation[1]),
                           "upper_angle_deg": np.rad2deg(observation[1] + observation[2]),
                           "upper_relative_angle_deg": np.rad2deg(observation[2]),
                           "applied_force_N": 0.0, "reward": 0.0,
                           "first_fall_time_s": "", "post_fall_elapsed_s": 0.0})
        print(f"Controller: {args.controller}; control interval: {dt:.3f} s; "
              f"frame_skip: {env.unwrapped.frame_skip}")
        print(f"Fall boundaries: +/-{env.get_wrapper_attr('fall_angle_deg'):g} degrees")
        if not args.no_fall:
            print(f"Control off at {args.fall_at:g} s; cart push {args.fall_force:g} N for "
                  f"{args.push_duration:g} s; trace {args.post_fall:g} s after first fall")
        while True:
            action, plant.phase = schedule(observation, elapsed)
            observation, reward, terminated, truncated, info = env.step(action)
            elapsed = info["elapsed_time"]
            trace_rows.append({"time_s": elapsed, "phase": info["phase"],
                               "cart_x_m": observation[0],
                               "lower_angle_deg": info["lower_angle_deg"],
                               "upper_angle_deg": info["upper_angle_deg"],
                               "upper_relative_angle_deg": info["upper_relative_angle_deg"],
                               "applied_force_N": info["applied_force"], "reward": reward,
                               "first_fall_time_s": info["first_fall_time"],
                               "post_fall_elapsed_s": info["post_fall_elapsed"]})
            total_reward += reward
            max_angles = np.maximum(max_angles, np.abs(absolute_angles(observation)))
            max_position = max(max_position, abs(observation[0]))
            if terminated or truncated:
                break
        print(f"Episode duration: {info['elapsed_time']:.3f} s (simulated)")
        print(f"Upright duration: {info['upright_time']:.3f} s")
        print(f"Total steps: {info['episode_steps']}")
        print(f"Final terminal reward: {info['terminal_reward']:.3f}")
        print(f"Total reward: {total_reward:.3f}")
        fall_label = "not reached" if info['first_fall_time'] is None else f"{info['first_fall_time']:.3f} s"
        print(f"First angle-limit crossing: {fall_label}")
        print(f"Post-fall trace: {info['post_fall_elapsed']:.3f} s")
        reason = ("post-fall trace complete" if info['trace_complete'] else
                  "nonfinite state" if terminated else "time limit")
        print(f"End reason: {reason}")
        print(f"Peak absolute angles: lower={np.rad2deg(max_angles[0]):.3f} deg, "
              f"upper={np.rad2deg(max_angles[1]):.3f} deg; peak |cart position|: {max_position:.5f} m")
        print(f"Links beyond angle limit: {info['fallen_links']}")
    finally:
        env.close()  # Flush RecordVideo/FFmpeg on completion or interruption.
        if trace_rows:
            video_dir.mkdir(parents=True, exist_ok=True)
            trace_path = video_dir / f"{prefix}.csv"
            with trace_path.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=trace_rows[0].keys())
                writer.writeheader()
                writer.writerows(trace_rows)
            print(f"Trace CSV: {trace_path}")
    if args.record:
        videos = sorted(video_dir.glob(f"{prefix}*.mp4"))
        if not videos:
            raise RuntimeError("Recording completed but no MP4 was produced")
        for video in videos:
            print(f"Video: {video}")


if __name__ == "__main__":
    main()
