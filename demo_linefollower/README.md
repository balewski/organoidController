# Two-sensor line-following robot

![linefollower plant halfway through its default simulation.](assets/plant.png)

The image is a frame from the middle of a recorded default run. Build the
shared **`rl-mujoco:1.0.0`** image first using the
[container setup instructions](../container/README.md).

A differential-drive robot follows a painted closed-loop line using **two
independent optical P controllers**: the left sensor controls only the left
motor, and the right sensor controls only the right motor. The robot has real
MuJoCo wheel-ground contacts, inertia, friction, a rear ball caster, finite motor
torque, and two downward-facing optical reflectance sensors.

The top of the loop is a **1.21 m horizontal straight** between the two
upper bends. The rest of the track keeps its alternating left and right turns.
The inset sits in the empty center, leaving the entire course visible.

## Run in the shared Podman image

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/demo_linefollower
source ./rl-py.sh
rl-py run_demo.py --record
open ../videos/linefollower-*.mp4
```

The default run stops after one lap, or after 60 simulated seconds if the robot
has not finished. Video and CSV outputs go to the shared top-level `videos/`
directory, alongside `demo_cartpole/`, `demo_cartpole2x/`, `demo_linefollower/`,
and `demo_invpendulum/`.
Output paths are resolved relative to the script, independently of the shell's
working directory. Recordings remain local and are excluded from Git.

This uses the shared ARM64 `rl-mujoco:1.0.0` image and OSMesa CPU rendering;
no macOS Python packages, display server, or GPU are needed. The helper mounts
the repository at `/work`, maps the current working directory, and uses the
existing Podman `/shared_volumes` share. It does not restart the VM.

To rebuild the image if needed:

```sh
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f ../container/Dockerfile ../container
```

## Optical proportional control

Each observation is exactly two reflectance readings, `[left, right]`, in
`[0, 1]`: dark paint is approximately 0.08 and light floor approximately 0.92.
For each side independently:

```text
wheel_speed = clip(base_speed + kp * (reflectance - target), 0, 14)  [rad/s]
```

Defaults: `base_speed=6 rad/s`, `kp=8 rad/s per reflectance unit`, `target=0.5`.
The sensor pair straddles the line edges. If the line moves under the left
sensor, its reflectance drops and **the left wheel slows**, turning left toward
the line. The same rule on the right turns right. There is no cross-wiring,
integral/derivative term, heading controller, or path planner.

The controller receives **no robot pose, track coordinates, tracking error,
heading, or lap progress**. Those values are measured only for plots, CSV, and
episode completion. MuJoCo velocity actuators track the two requested speeds
with torque limits; neither wheel is kinematically moved or teleported.

The optical model projects each downward beam onto the floor and averages a
nine-point, approximately 12 mm footprint over the painted line, with a 3 mm
edge transition and optional Gaussian sensor noise. This is a reflectance
approximation rather than a camera or photometric ray tracer. The same closed
polyline defines both the visible paint and sensor response. Off-line readings
return the light floor level. Both sensors and motor joints are named left/right
in `robot.xml` for straightforward tuning.

## Experiments

```sh
# Physics and CSV only:
rl-py run_demo.py
# Two laps, with a longer timeout:
rl-py run_demo.py --laps 2 --duration 90 --record
# Experiment with optical gain and forward speed:
rl-py run_demo.py --kp 12 --base-speed 6 --record
# Change noise and starting conditions:
rl-py run_demo.py --seed 3 --sensor-noise 0.01 --start-index 200 --record
# Start at the right end of the straight, heading left:
rl-py run_demo.py --start-index 112 --record
rl-py run_demo.py --lateral-offset 0.01 --heading-offset 3
# Change control interval: 10 * 2 ms = 20 ms:
rl-py run_demo.py --frame-skip 10
```

The default physics step is 2 ms and control interval is 50 ms (20 Hz). Commands
are held between samples. `--duration` is a simulation-time limit, not wall
time. The robot stops the episode on completing the requested lap count, losing
the line (body center more than 15 cm from it for 0.5 s), tipping over, or a
nonfinite state. A time limit truncates the run. Lap progress wraps smoothly at
the seam and is measured in the forward direction. Reward is forward progress
along the track in meters per step.

The model includes a 0.3 s passive settling period during reset, excluded from
the experiment clock. Initial position follows the selected track tangent;
there is no subsequent position correction. At extreme offsets both optical
sensors can see only white; this simple controller has no search/recovery mode.

## Tune the plant and track

| Setting | Default | Location |
| --- | --- | --- |
| Wheel radius / axle width | 0.04 m / 0.18 m | `robot.xml` |
| Main chassis mass | 0.55 kg | `robot.xml` |
| Optical sensor lead / separation | 0.12 m / 0.06 m | `robot.xml` |
| Motor command limits | 0–14 rad/s | `robot.xml`, environment/controller limits |
| Motor torque limit / velocity gain | ±0.12 N·m / 0.02 N·m·s/rad | `robot.xml` |
| Track width | 0.06 m | `--line-width` |
| Sensor noise standard deviation | 0.005 reflectance units | `--sensor-noise` |
| Closed-loop curve | 600 segments, six left bends, five right bends, one straight | `track.py` |

Paint is thin, noncolliding geometry: it does not guide the wheels mechanically.
`track.py` generates it at model load time, so visible geometry and sensor
readings stay aligned when the curve is edited. The initial radius is
`1.25 + 0.14 * cos(6*t)` meters, with x/y scaling of 1.15/0.90.
The points between the two upper peaks (indices 112 through 188 by default)
share one constant y coordinate. The straight is centered at index 150.
Retune speed/gain if geometry,
sensor spacing, line width, or timing changes substantially. Friction and sensor
parameters are illustrative rather than calibrated against specific hardware.

## Video, CSV, and verification

Recordings show the full loop, a close-up of the moving robot, a time counter,
lap count, and plots of both optical signals, wheel commands/measured speeds,
and tracking error. Green denotes left and orange denotes right. Output is
800×960 at 20 fps for the default interval. `ExactFrameRecordVideo` retains
Gymnasium recording behavior while correcting MoviePy's last-frame rounding.

The three time plots span one lap (0 to 38.25 s by default). Before recording,
a run without rendering measures the first lap or the time to an earlier stop.
The simulation then restarts with the same seed and starting conditions. On
longer runs the plots scroll, keeping the first lap's time span. The CSV
still covers the full run.

The trajectory plot on the right shows the steering response. **X** is right
minus left optical reflectance. **Y** is measured right minus left wheel speed
in rad/s. The gold dot marks the latest sample, green highlights the last second,
and the faint line shows the earlier path. These differences are computed for
display only. Each motor still uses its own sensor.

CSV files contain time, both reflectances, both speed commands, measured wheel
speeds and motor torques, robot x/y, tracking error, and laps. `--video-dir`
changes the output location for both formats. Unique timestamps preserve older
recordings. `assets/plant.png` is a tracked documentation image, not a video.

```sh
rl-py -m unittest -v test_linefollower.py
rl-py ../container/render_preview.py --demo demo_linefollower  # Extract the midpoint of the newest recording.
```

Verified default run (seed 7): one lap in **38.25 s**, 765 control steps,
**0.87 cm RMS** and **1.91 cm peak** tracking error. All ten tests passed,
including full circuits from six starting points, independent sensor wiring,
paint/floor discrimination, motor saturation, reset, and one-lap plot scrolling.
The 766-frame MP4 includes the reset frame. Its matching CSV records every
control interval. These results apply to the supplied geometry and defaults.

The repository `.gitignore` excludes shared `videos/` outputs in every clone.
