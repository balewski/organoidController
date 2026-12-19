# Double-pendulum cart in Podman

![cartpole2x plant halfway through its default simulation.](assets/plant.png)

The image is a frame from the middle of a recorded default run. Build the
shared **`rl-mujoco:1.0.0`** image first using the
[container setup instructions](../container/README.md).

This separate demo extends `demo_cartpole` with a second identical pendulum on
top of the first. The original demo is unchanged. It reuses `rl-mujoco:1.0.0`;
build the shared image once, with no macOS Python installation needed.

All demos write to the same top-level output directory, independently of the
shell's current directory:

```text
2026_organoidController/
├── container/           # shared Dockerfile and versioned image instructions
├── demo_cartpole/
├── demo_cartpole2x/
├── demo_linefollower/
├── demo_invpendulum/
└── videos/              # local recordings, CSV traces, and previews; not pushed
```

Demo source, static images, and the shared container build are tracked.
The root `.gitignore` excludes `videos/` and `.DS_Store` in every clone.

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/demo_cartpole2x
source ./rl-py.sh
rl-py run_demo.py --record
open ../videos/*.mp4

# Balance continuously without a scheduled fall:
rl-py run_demo.py --no-fall --record
# No cart force: observe the coupled passive dynamics.
rl-py run_demo.py --controller zero --no-fall --record
# Random cart force:
rl-py run_demo.py --controller random --no-fall --record
# 100 ms control interval:
rl-py run_demo.py --control-dt 0.1 --max-steps 200 --record
```

The default sequence balances both pendulums for **5 seconds**, turns off
feedback, pushes the cart at **100 N for 0.3 seconds**, then leaves the cart motor
off. After either pole first crosses 15°, it continues simulating and recording
for exactly **0.5 seconds**. The default seed crosses at 5.35 s and finishes at
5.85 s. The 0.5 s trace starts at the angular-limit crossing, not at the start of
the push. All motion comes from physical forces; poses and velocities are not
teleported. Both hinges remain passive throughout.

Change the sequence with `--fall-at`, `--fall-force`, `--push-duration`, and
`--post-fall`. All durations must be integer multiples of the control timestep.
`--no-fall` disables the scheduled push. `--max-steps` is a safety time limit;
if set too short, it can truncate a requested sequence.

The `rl-py` function works in any directory under `~/shared_volumes`, translating
the Mac path to the VM's existing `/shared_volumes` share. Inside this repository,
it mounts the repository root at `/work` and uses `/work/demo_cartpole2x` as the
working directory, making the sibling `videos/` folder available. Outside a Git
repository, it mounts only the current directory at `/work`. Add the absolute
`source` path to `~/.zshrc` if desired. No VM restart or changes to other running
containers are needed. To rebuild the shared image from this directory:

```sh
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f ../container/Dockerfile ../container
```

## Plant

- Rectangular cart: 0.50 × 0.32 × 0.24 m, 10 kg, slider limits ±1 m.
- Each rod: 2.4 m long, 0.035 m radius, 2 kg.
- Each tip ball: 0.18 m radius, 2 kg. The lower ball remains at the joint between
  the rods; the second rod begins at its center. Total rod length is 4.8 m.
- The upper joint `hinge2` rotates freely in the same x-z plane as the lower
  pendulum. It has **no actuator, damping, friction, spring, or angular stops**.
  It is a passive hinge, not MuJoCo's six-degree-of-freedom `freejoint`, which
  would allow the upper assembly to translate independently instead of staying
  attached. The hinge angle is relative to the lower rod.
- The only motor drives the cart, with command/force limits of ±100 N.
  Both pendulums respond to cart motion and gravity through mechanical coupling.

Edit `cartpole.xml` to change lengths, radii, explicit masses, friction, damping,
or actuator limits. The two rods have different colors only to distinguish them.
The custom `fall_angle_deg` value sets the health threshold (15° by default).
The cart-mounted orange guides visualize the lower pole's limits, and both
angle plots show their respective limits relative to vertical. Guide sites have
no mass or collision response. The physical upper hinge remains unrestricted
even though crossing an angle threshold starts the post-fall trace.

The front camera fits the entire stack. Videos include a top-right simulation
clock and plots underneath for cart displacement, lower absolute angle, upper
absolute angle, and applied cart force after saturation. Output is 880×1400,
normally 20 fps. Unique timestamped filenames preserve previous recordings.

Two plots sit side by side above the animation. Both use each link's angle
from vertical (degrees) on X.

- **Phase space** on the left shows each link's angular velocity (degrees per
  second) on Y. The upper link's absolute velocity is the lower link's
  velocity plus the relative rate at the upper hinge.
- **Trajectory** on the right shows applied cart force (N) on Y. Both links
  share the same force at each sample.

Green follows the lower link and purple the upper link.
Bright traces highlight the last second, and gold dots mark the latest samples.
The axes expand to fit the observed angles, velocities and force during the fall.

Phase labels distinguish balancing, the cart push, free falling, and post-fall
tracing. Plot markers show the push start (yellow) and first crossing (red).
Angle axes expand to keep the falling motion visible instead of clipping at 15°.
Every run also saves a matching CSV in `../videos/` with simulation time, phase,
cart position, both angles, relative upper angle, actual force, reward, crossing
time, and elapsed post-fall time. `--video-dir` changes the output directory.
Gymnasium may warn that the output directory already exists. A reset frame is
included, so video duration exceeds simulated episode duration by one frame.
`recorder.py` subclasses Gymnasium `RecordVideo` to correct MoviePy duration
rounding, ensuring the final trace frame is retained.

## State, control, and rewards

`DoubleCartPoleEnv` in `env_wrapper.py` uses Gymnasium's `MujocoEnv` with a
six-element observation space appropriate to the three physical degrees of
freedom:

```text
[cart_x, lower_angle, upper_relative_angle,
 cart_velocity, lower_angular_velocity, upper_relative_angular_velocity]
```

Angles are radians, distances meters, velocities per second. The upper angle
relative to vertical is `lower_angle + upper_relative_angle`. The action is a
one-element array containing cart force in N. `absolute_angles(observation)`
returns both links' angles relative to vertical.

The default `--controller balance` uses a discrete linear-quadratic regulator
(LQR) with feedback from all six state components. `controllers.py` derives a
local linear model from the loaded XML and control timestep, then solves for
feedback gains using NumPy. Dry friction is omitted only during linearization;
the actual simulation retains its friction, actuator saturation, and rail limits.
This is a local upright-balancing controller, not a swing-up controller.

The older `--controller pd` mode retains weak cart/lower-link feedback and zero
upper-link gains. It does not stabilize this double pendulum. To experiment with
that controller, specify gains in observation order:

```sh
rl-py run_demo.py --controller pd --no-fall --pd-gains 0.36 150.7 0 3.17 56.47 0
```

All feedback still produces only cart force; the upper hinge remains passive.
Use `--seed`, `--reset-noise`, and `--max-steps` to change starting conditions and
the time horizon. Physics uses 2 ms steps; `--frame-skip 25` gives 50 ms control
and `--frame-skip 50` gives 100 ms. Alternatively use `--control-dt`. Simulation
is not paced to wall time, and no sensor or transport delay is modeled.

The first time **either link's absolute angle exceeds ±15°**, survival time
freezes and the post-fall trace begins. The episode terminates after the trace,
or immediately if the state becomes nonfinite. Sparse rewards remain zero until
termination, then pay the frozen healthy control intervals in seconds once.
The failing interval and post-fall intervals are excluded. Time-limit truncation pays zero.
`--dense-reward` gives one per healthy step instead. The end-of-run report shows
duration, first crossing, post-fall trace length, steps, terminal reward, peak
angles, and which links are beyond the limit. The Python environment defaults to
`post_fall_seconds=0` for ordinary episodic RL; the demo requests 0.5 seconds.

Run checks inside the same image:

```sh
rl-py -m unittest -v test_cartpole2x.py
rl-py ../container/render_preview.py --demo demo_cartpole2x
```

Verification covers five-second balance across 20 seeds; complete balance/push/
post-fall sequences at 50 ms and 100 ms; exactly 0.5 s of post-fall simulation;
one-time sparse reward with frozen survival time; passive hinges; and the
dashboard. For default seed 7, crossing is at 5.35 s, completion at 5.85 s,
117 control steps, and terminal reward 5.30. No new image dependencies are needed.

All nine tests passed. The default recording has 118 frames
(including reset) at 20 fps, with a matching CSV of 118 samples. All frames
decoded successfully, including the final frame labeled `After fall: 0.50 s`.
