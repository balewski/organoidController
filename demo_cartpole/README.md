# Noisy cart-pole in Podman

![cartpole plant halfway through its default simulation.](assets/plant.png)

The image is a frame from the middle of a recorded default run. Build the
shared **`rl-mujoco:1.0.0`** image first using the
[container setup instructions](../container/README.md).

This demo uses the same angle-noise model and display conventions as
`demo_invpendulum`. A 2.4 m pole with a tip ball is balanced by a rectangular
cart on a finite rail. The default initial state is **+10°**, cart centered,
and both speeds zero.

| Simulated time | Motor-command delay | Pole-angle measurement noise |
| --- | --- | --- |
| 0 ≤ t < 3 s | 10 ms | None |
| 3 ≤ t < 6 s | 10 ms | Independent uniform samples within ±2° |
| 6 ≤ t < 12 s | 50 ms | Independent uniform samples within ±2° |
| t ≥ 12 s | 100 ms | Independent uniform samples within ±2° |

A 10 ms delay is present from startup. Angle noise starts at 3 s, before delay
increases to 50 ms at 6 s and 100 ms at 12 s. Both demos use this schedule.
Pole angular velocity is estimated by fitting a quadratic to the latest five
measured angles and differentiating it at the newest timestamp. Only current
and past data are used. The cart position and linear velocity remain noiseless.

Orange guides mark **±15°**, and a dashed line marks perfect upright alignment.
Both translate with the cart. The first true pole-angle crossing of **±30°**
is marked as control loss; the capped controller and simulation continue until
**±80°**. These are operational thresholds, not mechanical angular stops or a
proof that recovery is impossible. The cart now has **±10 m of travel** on a
20 m track. The default run stays more than 7 m from either end, so rail-end
constraints cannot cause its fall.

## Run with Podman

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/demo_cartpole
source ./rl-py.sh
rl-py run_demo.py --controller pd --record
open ../videos/cartpole-*.mp4
```

All Python/RL dependencies run inside the shared ARM64 `rl-mujoco:1.0.0`
image, using CPU rendering through OSMesa and FFmpeg. No macOS RL packages are
installed. The helper uses the existing VM share under `~/shared_volumes` and
does not restart the VM or disturb other containers. Source it by absolute
path to use `rl-py` from other directories under that share.

The shared top-level `videos/` holds timestamped MP4 and CSV files for all demos
and stays excluded from Git. Output paths are anchored to the script directory.
Static README images are tracked separately in each demo's `assets/` directory.

```sh
# Rebuild the image if needed:
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f ../container/Dockerfile ../container
# Physics and CSV without video encoding:
rl-py run_demo.py
# Clean baseline, with the same controller:
rl-py run_demo.py --noise-deg 0 --no-delay --max-steps 400 --record
# Same noisy/delayed experiment, with more available drive force:
rl-py run_demo.py --force-limit 150
# Compare with a backward difference of trailing five-angle averages:
rl-py run_demo.py --velocity-estimator angle_mean --angle-window 5 --record
# Change noise or controller gains:
rl-py run_demo.py --noise-deg 1 --seed 12 --record
rl-py run_demo.py --pd-gains 26.543 625.755 53.766 274.361 --record
# Change the sample interval (must be a multiple of the 2 ms physics step):
rl-py run_demo.py --control-dt 0.1 --max-steps 600 --record
# Gravity-only and random-force comparisons:
rl-py run_demo.py --controller zero --record
rl-py run_demo.py --controller random --record
```

Default control timestep is 50 ms (`--frame-skip 25`), with a 1200-step/60-second
safety limit. Simulation is not paced to wall time. Optional `--reset-noise`
adds initial state perturbations; its default is zero. `--initial-angle` sets
the initial pole lean. Changing the timestep or physical model may require
retuning gains.

## Display and data

The video uses the inverted-pendulum dashboard style, with live pole-angle,
derived angular-velocity, applied-force, and cart-position readings below the
clock. Cart actuation is reported in **newtons**, with its existing **±100 N**
limit; no unsupported motor-current conversion is assumed. This force saturation
represents the drive's available actuation. A calibrated force-per-ampere factor
would be needed to express it as a physical current limit.

Two plots sit side by side above the animation.

- **Phase space** on the left pairs true pole angle (degrees) with true angular
  velocity (degrees per second). Its vertical scale follows the physical motion.
- **Trajectory** on the right pairs measured input angle (degrees) with applied
  cart force (N). Its vertical scale matches the configured force cap.

Both use the angle time series range on X. Gold marks the latest sample,
green highlights the last second, and the faint line shows earlier motion.

Five time series show true/measured pole angle, true/estimated angular velocity,
commanded/applied force, response delay, and cart displacement. All time axes
have **integer labels at whole-second tick positions**. Their range stays
fixed from zero to the actual episode end throughout the video. A physics-only
pass determines that endpoint, then resets the plant, sensor history, and RNGs
before recording. No preview data are supplied to the estimator or controller.

The angle range starts at exactly **±16°** and expands symmetrically, with 15%
headroom, only after true or measured data exceed that range. The range never
shrinks during the episode. Orange event markers show delay/noise onset times.
The MP4 is 880×1376 at 20 fps for the default control interval. The camera and
rail remain stationary while the cart moves across the view. The framing
includes the default trajectory through its 80° fall; the long rail extends
beyond the viewport. World-fixed one-metre markers (gold at the origin) make
the cart's travel visible.
The readout also shows remaining rail-end clearance, and the cart-position
plot marks the actual XML travel limits.

CSV files contain true and measured states, raw and estimated angular velocity,
fitted angle, angle noise, commanded/applied/peak force, delay, control-loss
time, rail clearance and constraint activation, reward, and exact timestamps.
Minimum rail clearance and any slider-limit activation are tracked at every
physics step, not just at controller samples. Applied force is read from MuJoCo's
`qfrc_actuator[0]` after saturation. The recorder retains every frame, including
the reset state and terminal state, correcting MoviePy timestamp rounding.
The last control interval may be shorter than 50 ms; the clock/CSV show exact
physical time, while video frames remain uniformly spaced.

## Physics and controller

`cartpole.xml` was adapted from Gymnasium's `InvertedPendulum-v5` asset.
`CartPoleEnv` still wraps that environment for model loading and rendering.
It integrates each 2 ms physics step directly to implement command history,
force limits, and the custom 30°/80° thresholds instead of Gymnasium's stock
0.2-radian termination rule. Episode truncation is enforced by the wrapper.

| Parameter | Default |
| --- | --- |
| Cart dimensions / mass | 0.50 × 0.32 × 0.24 m / 10 kg |
| Pole length / radius / mass | 2.4 m / 0.035 m / 2 kg |
| Tip ball radius / mass | 0.18 m / 2 kg |
| Slider range | ±10 m, soft MuJoCo joint limits |
| Slider Coulomb friction / damping | 0.2 N / 1 N·s/m |
| Hinge Coulomb friction / damping | 0.0002 N·m / 0.005 N·m·s/rad |
| Motor `gear` | 1; command is cart force in N |
| Motor `ctrlrange` / `forcerange` | ±100 N |
| Guide / control-loss / final stop angles | 15° / 30° / 80° |
| Physics timestep | 0.002 s |

Joint limits are soft constraints, so small excursions beyond ±10 m can occur
if a different experiment reaches a rail end. The supplied run activates no
slider-limit constraints. Geometry contacts are disabled as in the previous model; no ground
impact is simulated during the fall. Parameters are illustrative, not hardware
calibration. XML edits take effect on the next run without rebuilding the image.

Observations are `[cart_position, measured_pole_angle, cart_velocity,
estimated_pole_angular_velocity]`, in metres/radians and seconds. Full-state PD
feedback computes the force from their weighted sum:

```text
force = clip(Kx*x + Ktheta*theta_measured + Kv*x_dot + Komega*omega_estimated,
             -100 N, +100 N)
```

`--force-limit` changes both command and physical force saturation together;
without that option the XML limits apply. The positive signs are intentional
for this inverted cart-pole. Default gains
are `26.543, 625.755, 53.766, 274.361`, designed from the linearized upright
plant and checked in the nonlinear simulation. They replace the old weak gains,
which reached the rail before the new noise experiment began from +5°.
The controller performs balancing, not swing-up.

Angle errors are sampled once per control tick. Quadratic estimation starts
with zero speed for the first sample, a linear slope for two samples, then a
quadratic fit to up to five samples. The derivative is evaluated at the newest
time; no future points, centered smoothing, or clean angular velocity enter
the controller. Actual timestamps handle the shortened final interval. The
proportional term uses the current noisy angle. `--velocity-estimator angle_mean`
provides the causal running-average comparison; window 1 disables its smoothing.

Every physics step applies the latest queued force command timestamped at or
before `time - delay(time)`. No available command means zero force. Command
and physical-force caps remain fixed as delay grows. Motor electrical dynamics
are not modeled. Rendering reads cached sensor data and cannot change noise
samples, state estimation, or the physical trajectory.

## Rewards and verification

Default reward is zero until termination at ±80° (or a nonfinite state), then
pays the time before the first ±30° crossing, excluding its 2 ms crossing step.
Time-limit truncation pays zero. `--dense-reward` gives one per control step
before control loss. Reset clears command/filter history and episode counters.

```sh
rl-py -m unittest -v test_cartpole.py
rl-py ../container/render_preview.py --demo demo_cartpole
```

Tests cover initialization, moving angle guides, causal quadratic estimation,
noise onset/bounds/reset, delay transitions, force saturation, continuation
from control loss to 80°, noiseless control at 50/100 ms, dashboard rendering,
and exact recording frame order. Generated videos and CSVs remain local.

All 12 tests passed. With seed 7, control loss occurs at **13.722 s**, followed
by the **80.0327°** stop at **14.402 s**. The controller remains capped at 100 N
throughout the additional 0.680 s of falling. Maximum cart displacement is
2.864 m and the minimum rail-end clearance is **7.136 m**. No rail-limit
constraint activates at any physics step.

With only the force cap raised to **150 N**, the same seed, gains, noise,
delay, and track keep the pole upright for the entire **60 s** run, with its
angle remaining within ±15° and no rail-limit constraint.
This controlled comparison establishes the importance of actuator saturation
in the default failure, while retaining noise and delay as the destabilizing
conditions. It does not claim that any force cap prevents all possible failures.

The verified MP4 contains 290 frames at 20 fps (14.50 s including reset and the
short final step). Every frame decoded successfully. CSV checks independently
verified the causal quadratic derivative, PD force, delayed actuation, noise
and force bounds, both delay stages, and control-loss/termination timing.

The repository `.gitignore` excludes shared `videos/` outputs in every clone.
