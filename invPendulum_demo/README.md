# Motor-shaft inverted pendulum

![Inverted pendulum rigidly attached to a horizontal motor shaft, with a fixed base and orange angular guides.](assets/plant.png)

A fixed electric motor directly drives an inverted pendulum mounted on its
horizontal shaft. The rod, tip ball, hub, and shaft rotate together about **one
actuated hinge**. The motor housing and pivot remain stationary. A PD controller
uses shaft angle and angular velocity to balance the pendulum upright.

## Run with Podman

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/invPendulum_demo
source ./rl-py.sh
rl-py run_demo.py --record
open ../videos/invPendulum-*.mp4
```

The default run starts about 8° from upright with **90 ms of motor-command
delay**, producing large oscillations. After **10 simulated seconds**, delay
increases by **20 ms per second** while motor current remains capped at **±2 A**.
The run stops beyond ±45° when even immediate maximum braking cannot catch the
fall before horizontal (about 13.05 s with the default seed). A 60 s safety
time limit bounds experiments that remain recoverable.

Video and CSV files go to the shared top-level `videos/` directory;
they stay local and are excluded from Git. The output path is anchored to the
script location, so launching from another working directory works too.

The demo reuses the existing ARM64 `rl-mujoco:latest` image, with Gymnasium,
MuJoCo, OSMesa headless rendering, and FFmpeg. No macOS Python packages or new
image dependencies are needed. `rl-py` works under `~/shared_volumes`, maps the
repository into `/work`, and keeps the existing Podman VM running undisturbed.

To rebuild the image if needed:

```sh
podman build --platform linux/arm64 -t rl-mujoco:latest -f Containerfile .
```

## Plant and motor

`pendulum.xml` contains the complete physical and visual model. The shaft lies
along the y axis, and the pendulum rotates in the x-z plane. Angle zero is
vertical upward; a positive angle leans toward +x. Positive motor torque
increases the angle. The shaft joint has no mechanical angle stops.

| Parameter | Default | Meaning |
| --- | --- | --- |
| Rod length / radius / mass | 0.60 m / 0.012 m / 0.15 kg | Rigid shaft-mounted rod |
| Tip ball radius / mass | 0.055 m / 0.12 kg | Concentrated tip load |
| Pivot height | 0.27 m | Fixed motor-shaft center above the base |
| Joint `armature` | 0.001 kg·m² | Additional motor rotor inertia |
| Joint `damping` | 0.02 N·m·s/rad | Viscous bearing drag |
| Joint `frictionloss` | 0.005 N·m | Coulomb bearing friction |
| Motor `gear` | 1 | Direct torque drive |
| Motor `ctrlrange` / `forcerange` | ±1 N·m | Command and independent torque saturation |
| `torque_constant` | 0.5 N·m/A | Converts motor current to torque |
| `current_limit` | 2 A | Hard absolute current cap, unchanged as delay grows |
| Physics timestep | 0.002 s | MuJoCo integration step |
| `fall_angle_deg` | 45° | Angular boundary and visual guides |

The motor uses the ideal relation `torque = torque_constant * current`, with
rotor inertia and bearing losses. The environment sets both MuJoCo torque
limits to `±torque_constant * current_limit` when loading the XML. Change the
custom current and torque-constant parameters, or their CLI overrides, to tune
these limits. Current is algebraic; winding inductance/resistance, voltage and
back-EMF limits, encoder quantization, gearbox backlash, and housing collisions
are not modeled. Parameters are illustrative, not measured motor specifications.

Orange guides are fixed, massless, noncolliding angular references. Their angles
and the health threshold both use `fall_angle_deg`; they do not mechanically
prevent rotation. XML edits are loaded on the next run without rebuilding the
container. Custom `--xml` files must preserve the named joint, body, encoder and
torque sensors, guides, and camera.

## Controller and observations

The observation is `[shaft_angle_rad, shaft_velocity_rad_s]`, read from MuJoCo's
joint-position and joint-velocity sensors. The action is a one-element array
containing desired motor torque in N·m:

```text
torque = clip(-kp * angle - kd * angular_velocity, motor_min, motor_max)
```

Default gains are `kp=4 N·m/rad` and `kd=0.6 N·m·s/rad`. Torque acts directly
on the pendulum shaft; the simulation integrates the physical response without
changing the position or velocity artificially. The controller is intended for
balancing near upright, with initial conditions inside the health threshold.

```sh
# No recording: physics and CSV only.
rl-py run_demo.py
# Stable reference with response delay disabled:
rl-py run_demo.py --no-delay --duration 20 --record
# Tune initial delay, ramp start, ramp rate, and the fixed current cap:
rl-py run_demo.py --response-delay 0.09 --delay-ramp-start 10 --delay-ramp-rate 0.02 --current-limit 2 --record
# Change gains and initial lean:
rl-py run_demo.py --kp 4 --kd 0.6 --initial-angle -12 --record
# 100 ms control loop: 50 physics steps at 2 ms each.
rl-py run_demo.py --frame-skip 50 --record
# Switch off torque and let gravity destabilize the pendulum.
rl-py run_demo.py --controller zero --record
# Random torque, for comparison:
rl-py run_demo.py --controller random --record
```

The default control interval is 50 ms (`--frame-skip 25`). The controller reads
the current encoder state and queues a capped torque command. At every 2 ms
physics step the motor applies the latest queued command whose timestamp is
at or before `time - delay(time)`, holding it until the next command arrives.
Motor output is zero until the first delayed command arrives. The delay is:

```text
delay(time) = response_delay + delay_ramp_rate * max(0, time - delay_ramp_start)
```

Commands are capped before queuing and again when applied; MuJoCo also enforces
the force limit. Growing delay never raises the current cap. Ramp rate must be
less than 1 s/s so the source timestamp continues moving forward. Set
`--delay-ramp-rate 0` for a constant-delay experiment.

`--duration` controls the simulation time limit, rounded
up to a whole control step; execution is not paced to wall time. `--reset-noise`
adds independent uniform initial angle/velocity perturbations in rad and rad/s
(default ±0.005). `--seed` makes these reproducible. The encoder readings have
no additional observation noise.

The demo checks recoverability at each control step outside ±45°. A separate
copy of the physical state receives immediate maximum opposing torque, with
zero delay. If that copy reaches horizontal (±90°) before its outward velocity
reverses, the upright catch is lost under the current cap and the episode ends.
Otherwise the main simulation continues with its delayed controller. The probe
does not alter the live state. This criterion concerns catching the upright
fall; it does not rule out a later swing-up maneuver. A nonfinite state also
terminates the episode.

Default rewards remain zero until termination, then pay the accumulated upright
seconds before the **first** ±45° crossing, excluding that crossing step.
Subsequent recoverable excursions do not add upright time. Reaching the time
limit is a truncation and pays zero terminal reward. `--dense-reward` gives one
per step before the first crossing instead. For reusable API compatibility,
`MotorPendulumEnv()` defaults to no delay and termination on the first crossing;
`run_demo.py` enables the delay ramp and `require_unrecoverable=True`.

## Outputs and verification

The MP4 includes a plant view, top-right time counter, and four plots: shaft
angle, angular velocity, commanded/applied current, and response delay. Dashed
lines show the ±45° and ±2 A boundaries; a vertical marker shows the ramp start.
It is 800×1080 at 20 fps for the default timestep. Applied current is derived
from the actuator-force sensor and torque constant. The CSV includes both
torque and current, per-control-step peak/mean current, delay, first crossing,
and the braking-probe outcome, including the reset sample.
Timestamped `invPendulum-*` filenames preserve earlier recordings. Override the
output directory with `--video-dir`.

`recorder.py` subclasses Gymnasium `RecordVideo` to preserve every frame despite
MoviePy duration rounding and NumPy frame-timestamp precision loss. A regression
test checks the entire encoded frame sequence, including its final frame.
The reset frame makes the
video one frame longer than the simulated duration. The tracked README image
is stored separately under `assets/`.

```sh
rl-py -m unittest -v test_inv_pendulum.py
rl-py render_preview.py
```

Verification checks the fixed pivot and direct motor attachment, encoder
readings, positive/negative torque response and saturation, 20-second balance
from ±8° and ±12° at 50 ms and 100 ms intervals, zero-torque falling, rewards,
reset behavior, invalid configurations, and dashboard rendering. Additional
checks cover command delay and queue reset, current saturation at physics-step
resolution, growing oscillations and eventual loss of recovery, and the braking
probe's independence from the live state.

All 12 tests passed. The default seed-7 delayed run produced 10.42° RMS angle
over seconds 2–10. Its first ±45° crossing at 11.95 s was still recoverable
under ideal immediate braking. It stopped at **13.05 s**, at **47.28°** and
**151 ms delay**; even maximum braking then reached horizontal within 0.258 s.
Peak current was exactly 2 A (1 N·m). The terminal reward was 11.9 upright
seconds. The verified MP4 has 262 frames, including reset, at 20 fps (13.10 s);
all frames decoded without errors. The CSV was checked against every PD
command, delayed applied torque, current limit, and delay-ramp value.

To exclude recordings in a fresh clone:

```sh
printf '\n/videos/\n.DS_Store\n' >> "$(git rev-parse --git-path info/exclude)"
```
