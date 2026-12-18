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

The default run starts about 8° from upright and balances for 20 simulated
seconds. Video and CSV files go to the shared top-level `videos/` directory;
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
| Physics timestep | 0.002 s | MuJoCo integration step |
| `fall_angle_deg` | 15° | Episode health threshold and visual guides |

The motor is an ideal bounded torque source with rotor inertia and bearing
losses. Winding current dynamics, voltage limits, encoder quantization, transport
delay, gearbox backlash, and housing collisions are not modeled. Parameters are
illustrative and can be adjusted to match measured hardware.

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
# Change gains and initial lean:
rl-py run_demo.py --kp 4 --kd 0.6 --initial-angle -12 --record
# 100 ms control loop: 50 physics steps at 2 ms each.
rl-py run_demo.py --frame-skip 50 --record
# Switch off torque and let gravity destabilize the pendulum.
rl-py run_demo.py --controller zero --record
# Random torque, for comparison:
rl-py run_demo.py --controller random --record
```

The default control interval is 50 ms (`--frame-skip 25`). Commands are held
through each interval. `--duration` controls the simulation time limit, rounded
up to a whole control step; execution is not paced to wall time. `--reset-noise`
adds independent uniform initial angle/velocity perturbations in rad and rad/s
(default ±0.005). `--seed` makes these reproducible. The encoder readings have
no additional observation noise.

An episode terminates when the absolute shaft angle exceeds 15°, or the state
becomes nonfinite. Default rewards are zero during healthy steps, then pay
accumulated upright seconds once on termination, excluding the failing step.
Reaching the time limit while balanced is a truncation and pays zero terminal
reward. `--dense-reward` gives one per healthy step instead.

## Outputs and verification

The MP4 includes a plant view, top-right time counter, and plots of shaft angle,
angular velocity, and commanded/applied motor torque. It is 800×960 at 20 fps
for the default timestep. Actual torque is read from the actuator-force sensor.
The CSV stores every sample, including the reset state, for later analysis.
Timestamped `invPendulum-*` filenames preserve earlier recordings. Override the
output directory with `--video-dir`.

`recorder.py` subclasses Gymnasium `RecordVideo` to preserve the final frame
despite MoviePy floating-point duration rounding. The reset frame makes the
video one frame longer than the simulated duration. The tracked README image
is stored separately under `assets/`.

```sh
rl-py -m unittest -v test_inv_pendulum.py
rl-py render_preview.py
```

Verification checks the fixed pivot and direct motor attachment, encoder
readings, positive/negative torque response and saturation, 20-second balance
from ±8° and ±12° at 50 ms and 100 ms intervals, zero-torque falling, rewards,
reset behavior, invalid configurations, and dashboard rendering.

All seven tests and Gymnasium's API check passed. The default seed-7 run stayed
upright for 20 s (400 steps), ended at −0.0374°, and used at most 0.5659 N·m.
The verified MP4 has 401 frames, including reset, at 20 fps; all frames decoded
without errors. Its CSV was checked against every PD torque command.

To exclude recordings in a fresh clone:

```sh
printf '\n/videos/\n.DS_Store\n' >> "$(git rev-parse --git-path info/exclude)"
```
