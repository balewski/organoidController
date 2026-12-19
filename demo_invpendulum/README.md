# Motor-shaft inverted pendulum

![invpendulum plant halfway through its default simulation.](assets/plant.png)

The image is a frame from the middle of a recorded default run. Build the
shared **`rl-mujoco:1.0.0`** image first using the
[container setup instructions](../container/README.md).

A fixed motor directly drives a rod and tip ball about one horizontal shaft.
The default experiment starts at **+10° and exactly zero speed**. The controller
receives measured angle and velocity from a **quadratic fit to the latest five
angle samples**, differentiated at the newest sample. Only current and past
measurements are used; no future information or centered window is involved.
The video shows both inputs and applied motor current below the time display.

| Simulated time | Angle measurement noise | Motor-command delay |
| --- | --- | --- |
| 0 ≤ t < 3 s | None | 10 ms |
| 3 ≤ t < 6 s | Independent uniform samples within ±2° | 10 ms |
| 6 ≤ t < 12 s | Independent uniform samples within ±2° | 50 ms |
| t ≥ 12 s | Independent uniform samples within ±2° | 100 ms, held thereafter |

Orange guides mark **±15°**; the dashed upright line marks **0°**. These are
visual references, not mechanical stops. The first true-angle crossing of
**±30° marks control loss**, but the simulation and capped controller continue
until the true angle **exceeds ±80°**. Both checks run every 2 ms. The 30° marker
is an operational threshold, not a claim that recovery is mathematically
impossible. Noise alone cannot trigger either event. A 60-second safety time
limit bounds experiments that remain upright.
The scenario can end before later delay stages if the pendulum falls sooner.

## Run with Podman

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/demo_invpendulum
source ./rl-py.sh
rl-py run_demo.py --record
open ../videos/invPendulum-*.mp4
```

Video and CSV files go to the shared top-level `videos/`, which stays local and
is excluded from Git. Output paths are anchored to the script directory.
The demo uses the shared ARM64 `rl-mujoco:1.0.0` image with OSMesa and FFmpeg;
no Python packages are installed on macOS. The helper works under
`~/shared_volumes` and leaves the running Podman VM and other containers alone.

```sh
# Rebuild the image if needed:
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f ../container/Dockerfile ../container
# Physics and CSV without recording:
rl-py run_demo.py
# Noiseless, zero-delay recovery from the +15-degree guide:
rl-py run_demo.py --initial-angle 15 --noise-deg 0 --no-delay --velocity-estimator angle_mean --angle-window 1 --duration 20 --record
# Compare with a backward difference of five-sample trailing angle averages:
rl-py run_demo.py --velocity-estimator angle_mean --angle-window 5 --record
# Change controller gains or measurement noise:
rl-py run_demo.py --kp 3 --kd 0.3 --noise-deg 2 --record
# Gravity-only or random-drive comparisons:
rl-py run_demo.py --controller zero --record
rl-py run_demo.py --controller random --record
```

## Calculated current limit

At 15° and zero speed, the current must overcome gravity and bearing friction
before it can accelerate the pendulum toward upright. The environment evaluates
MuJoCo's gravity torque at both ±15°, using the full model mass distribution.
For the supplied plant and torque constant `Kt = 0.5 N·m/A`:

```text
gravity torque at 15°            = 0.297069 N·m
Coulomb bearing friction         = 0.005000 N·m
breakaway current                = (0.297069 + 0.005000) / 0.5
                                 = 0.604139 A
chosen restoring current cap     = 1.10 × breakaway current
                                 = 0.664552 A
corresponding torque cap         = 0.332276 N·m
```

At the breakaway threshold there is no restoring acceleration; the chosen
**10% reserve** makes recovery possible. This is an explicit design margin,
not a unique minimum current for every recovery trajectory. Noiseless,
zero-delay tests with smoothing disabled confirm the PD controller returns from both +15° and −15°
with zero initial speed. The same current limit remains fixed during the
noise/delay experiment; it does not guarantee recovery with delayed noisy input.

`--recovery-margin` changes the reserve factor (must exceed 1).
`--current-limit` explicitly overrides the calculated cap. Changing the XML
masses, geometry, bearing friction, guide angle, or torque constant recalculates
it on the next run. The calculation, chosen cap, and any override print at startup.
Commanded torque, delayed torque, and MuJoCo actuator force are all saturated.

Current is modeled algebraically as `I = torque / Kt`. The plant includes rotor
inertia and bearing losses, but no winding inductance/resistance, voltage limits,
or back-EMF dynamics. These illustrative parameters are not calibrated motor data.

## Feedback and delay

The default PD gains are `kp=3 N·m/rad`, `kd=0.3 N·m·s/rad`:

```text
measured_angle[k] = true_angle[k] + uniform_noise[k]
fit angle(t) = a + b*(t - now) + c*(t - now)^2 to the latest 5 measurements
input_velocity[k] = b
torque_command[k] = clip(-kp * measured_angle[k] - kd * input_velocity[k], ±torque_cap)
```

The default sample interval is 50 ms (`--frame-skip 25` with 2 ms physics).
Initial measured velocity is zero. From t=3 s, a fresh independent uniform
angle error within ±2° is drawn once per sample. The least-squares quadratic
uses timestamps from `now - 0.20 s` through `now` once five samples are available.
Evaluating its derivative at `now` estimates the current speed without the lag
of a centered-time estimate. Velocity inherits the angle noise; no separate
velocity noise is added. One sample gives zero initial velocity, two give a
linear slope, and three or more use a quadratic. Actual timestamps handle the
shortened final interval. Reset clears all history.

For five evenly spaced samples, the derivative is equivalently
`dot([26, -27, -40, -13, 54], oldest_to_newest_angles) / (70 * dt)`.
This is a causal endpoint Savitzky–Golay derivative; see the
[SciPy coefficient documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_coeffs.html).
The implementation uses NumPy least squares and does not require SciPy.

`--velocity-estimator angle_mean` instead takes a backward difference of
successive trailing angle averages, with `--angle-window 5` by default.
Startup uses only available samples, including the reset angle, with no zero
padding. This comparison mode has approximately 100 ms of averaging lag plus
the backward-difference lag. Use `--angle-window 1` with this mode to disable
averaging. Quadratic mode requires a window of at least three samples.

The PD proportional term uses the current noisy measured angle; its derivative
term, live velocity readout, and plotted input use the selected estimate.
The controller never uses the clean physical velocity. `--seed` controls
reproducibility (default 7). Rendering and telemetry read cached measurements
and do not resample noise or change the filter history.

Commands enter a timestamped history. At every physics step, the actuator
applies the latest command dated at or before `time - delay(time)`, or zero if
none exists. Delay jumps occur at exactly 6 and 12 seconds. A jump selects an
older history sample; this models a changing command-response lag. The cap
applies before queuing, on application, and in the MuJoCo actuator itself.
`--no-delay` disables the schedule; `--noise-deg 0` disables measurement noise.

The true-state stop is checked after every 2 ms integration step, so the last
control interval can be shorter than 50 ms. Terminal reward pays the accumulated
time before the first ±30° crossing once, at the ±80° stop, excluding the 2 ms
control-loss crossing step. Other rewards are zero; time-limit truncation
pays zero. `--dense-reward` instead pays one per control step before control
loss. The previous recovery-probe stop rule and continuously increasing delay
have been replaced by this scenario.

## Plant parameters

`pendulum.xml` uses SI units. The motor housing and pivot stay fixed; the shaft,
rod, and tip ball rotate together in the x-z plane about the +y axis. Positive
angle leans toward +x; positive torque increases that angle.

| Parameter | Default |
| --- | --- |
| Rod length / radius / mass | 0.60 m / 0.012 m / 0.15 kg |
| Tip ball radius / mass | 0.055 m / 0.12 kg |
| Pivot height | 0.27 m |
| Rotor `armature` | 0.001 kg·m² |
| Bearing `damping` | 0.02 N·m·s/rad |
| Bearing `frictionloss` | 0.005 N·m |
| Direct-drive `gear` | 1 |
| `torque_constant` | 0.5 N·m/A |
| `guide_angle_deg` / `loss_angle_deg` / `fall_angle_deg` | 15° / 30° / 80° |
| Physics timestep | 0.002 s |

XML edits take effect without rebuilding the container. The environment
replaces the XML's placeholder actuator torque limits with the calculated
current-based limits. Geometry has no housing collisions or mechanical stops.

## Output and checks

The 1080×1080 MP4 shows the pendulum between two plots.

- **Phase space (left)** shows true angle in degrees on X and true angular
  velocity in degrees per second on Y. The vertical scale follows the simulated
  velocity independently of noise in the controller's velocity estimate.
- **Trajectory (right)** pairs measured input angle in degrees on X with
  applied motor current in amperes on Y at the same simulation time.

In both plots, gold marks the newest sample, green traces the last second,
and the muted line shows earlier motion. Both angle scales expand with the
angle time series during a fall.

The four time series below the plant show true/measured angle, true/smoothed
velocity, commanded/applied current, and delay. Orange event markers identify
noise onset and delay changes.
Time tick positions and labels use whole seconds in both demos.
Each time series uses a fixed range from zero to the actual episode end throughout
the video. A physics-only pass determines that endpoint before recording; the
plant, filter history, noise RNG, and action RNG are then reset with the same
seed. This fixes the display scale without supplying future measurements to
the controller. The angle axis starts at exactly **±16°**, keeping the ±15°
guides visible. It expands symmetrically with 15% headroom only after a true or
measured angle exceeds ±16°; it never shrinks within an episode.
The CSV records raw finite-difference velocity, estimated input velocity,
the smoothed/fitted angle, selected estimator, angle noise, current cap,
per-interval peak/mean current, control-loss flag/time, rewards, and exact
simulation timestamps. `smoothed_angle_deg` is the fitted endpoint angle in
quadratic mode and the trailing mean in `angle_mean` mode. Applied current comes
from MuJoCo's actuator-force sensor divided by `Kt`.

`recorder.py` subclasses Gymnasium `RecordVideo` and corrects MoviePy frame
count and timestamp rounding so every captured frame, including the terminal
state, is retained. At the default timestep the video runs at 20 fps. It has
one reset frame and one frame per control step, including any shortened final
step; the on-screen clock and CSV carry exact physical time.

```sh
rl-py -m unittest -v test_inv_pendulum.py
rl-py ../container/render_preview.py --demo demo_invpendulum
```

Tests cover exact initialization, recovery-current calculation and recovery
from both ±15° states, bounded noise and derivative propagation, seed/reset
reproducibility, delay transitions and command history, current saturation,
true-state termination at physics resolution, rendering, and every recorded
frame. The tracked README image is extracted from the middle of a recorded default run.

In an earlier comparison with zero initial delay, over seeds 0–9 with identical
gains, noise, current cap, and delay schedule, the quadratic estimate delayed the ±30° control-loss crossing
for every seed. It has less tracking lag, but more noise: with independent
±2° uniform errors at 50 ms, the noise-only speed standard deviation is about
25.75°/s for the five-point endpoint fit versus 6.53°/s for the differentiated
five-point mean. Better tracking outweighed that noise in this experiment;
results may differ with other gains or noise levels.

Tests verify exact quadratic derivatives under constant acceleration,
nonuniform final timestamps, independence from future samples, trailing-mean
startup/eviction, reset, and continued capped actuation from ±30° to ±80°.
Both ±15° noiseless, zero-delay recovery checks with smoothing disabled end
within 0.04° of upright after 20 s.

The default seed-7 quadratic
run first crosses ±30° at **15.046 s**, then stops at **15.444 s**, at a true
angle of **+80.1072°**. It traces 0.398 s after control loss and keeps current
within **±0.664552 A**. All 310 video frames decoded successfully, including
the terminal state. Every CSV velocity estimate was checked against an
independent fit using only the latest five available angles and timestamps;
PD commands, noise/delay bounds, current saturation, and stop/reward timing
were also verified.

The repository `.gitignore` excludes shared `videos/` outputs in every clone.
