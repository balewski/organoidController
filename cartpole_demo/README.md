# Cart-pole in Podman

![Single pendulum: rectangular cart, tall pole with a tip ball, and orange angular limits.](assets/plant.png)

Python and all RL dependencies run inside `rl-mujoco:latest`. The image uses
native Linux ARM64, Python 3.11, CPU rendering through OSMesa, and system FFmpeg.
The project and videos stay on the Mac through a bind mount. All demos share
the top-level output directory:

```text
2026_organoidController/
├── cartpole_demo/
├── cartpole2x_demo/
├── linefollower_demo/
├── invPendulum_demo/
└── videos/              # local recordings, CSV traces, and previews; not pushed
```

The default output path is anchored to the script location, so launching a demo
from another working directory still writes to this shared `videos/` directory.
Only demo source directories are tracked. This checkout excludes `/videos/`
and `.DS_Store` through `.git/info/exclude`. To apply the same local exclusions
after cloning elsewhere:

```sh
printf '\n/videos/\n.DS_Store\n' >> "$(git rev-parse --git-path info/exclude)"
```

## Build and run from any shared directory

```sh
podman machine list
# Only if the existing machine is stopped:
podman machine start

cd /Users/balewski/shared_volumes/2026_organoidController/cartpole_demo
podman build --platform linux/arm64 -t rl-mujoco:latest -f Containerfile .
```

Your existing Podman VM maps `/Users/balewski/shared_volumes` to
`/shared_volumes`. It has an unrelated running container; by your choice the VM
was left undisturbed and this helper is limited to `~/shared_volumes` and all its
subdirectories. It translates the host path to the existing VM path before
mounting the repository at `/work` and selecting the current subdirectory as
the container working directory. This makes the sibling output folder writable.

Activate the helper from any directory (no Python environment activation needed):

```sh
source /Users/balewski/shared_volumes/2026_organoidController/cartpole_demo/rl-py.sh
```

Add that `source` line to `~/.zshrc` if you want it in future shells. Your shell
startup files have not been edited. Then, from any directory under
`~/shared_volumes`:

```sh
rl-py -c 'import gymnasium, mujoco; print(gymnasium.__version__, mujoco.__version__)'
rl-py my_script.py
```

Use `rl-py -i` for an interactive Python prompt. Paths passed to Python are
container paths: this repository is visible under `/work`, and the working
directory is `/work/cartpole_demo` when invoked from this demo. Outside a Git
repository, the helper mounts only the current directory at `/work`. Using directories outside
`~/shared_volumes` would require adding VM shares; this setup does not restart or
reconfigure your VM. The function does not change your shell's Python installation.

## Run experiments

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/cartpole_demo
rl-py run_demo.py --controller pd --record
rl-py run_demo.py --controller random --record

# 100 ms control interval, 20 simulated seconds:
rl-py run_demo.py --controller pd --control-dt 0.1 --max-steps 200 --record
# Equivalent timing using the supplied 2 ms physics timestep:
rl-py run_demo.py --controller pd --frame-skip 50 --max-steps 200

# Larger initial perturbation:
rl-py run_demo.py --controller pd --seed 12 --reset-noise 0.05
# Stronger reference gains for sustained balancing:
rl-py run_demo.py --controller pd --pd-gains 0.523 221.653 4.659 83.042 --record

# Open recorded videos in the default macOS player:
open ../videos/*.mp4
```

The default time limit is 400 steps at 50 ms, or 20 simulated seconds. Weak PD
control is intentional: with seed 7 the tall pole falls naturally at about
15.4 s. Other seeds, timesteps, or physical parameters change the fall time.
There is no timed disturbance or forced termination at 15 s.

Simulation is not paced to wall time. `--record` uses Gymnasium `RecordVideo`
at 800×920 and 20 fps (10 fps for 100 ms). The plant occupies the top of the
video, with a simulation-time counter in the top-right corner. Below it are
synchronized plots of cart displacement (m), pole angle (degrees), and actual
applied actuator force (N), all versus simulated time. Force comes from MuJoCo
after actuator saturation and is plotted as a held signal over each control
interval. The angle plot also shows the ±15° limits. `dashboard.py` draws these
overlays using Pillow, already included in the image. Omit `--record` to run
physics without encoding frames.
Recordings have unique timestamped names in `../videos/`; change the location
with `--video-dir`. Gymnasium may warn that this folder already exists; the
unique names preserve previous recordings. Recording includes the reset frame,
so video duration is one frame longer than simulated episode duration. For
other control intervals the video FPS is rounded to the nearest positive integer.

## Physics and control

`cartpole.xml` was extracted from the image's installed Gymnasium
`InvertedPendulum-v5` asset and then customized. The cart is now a rectangular
0.50 × 0.32 × 0.24 m box (10 kg). The pole is 2.4 m long, four times the original
0.6 m, with a 0.18 m radius ball on top. The rod and ball each weigh 2 kg; masses
are explicit so visual size edits do not silently change mass. The rod is
centered vertically, without the original 1 mm tip offset.

Orange ±15° guide rays are massless, noncolliding sites attached to the cart.
They translate with it while remaining fixed relative to vertical; they do not
rotate with the pole or act as mechanical stops. `fall_angle_deg` in the XML is
the shared source for both guide angles and the episode termination threshold.
The front camera includes the tall pole and guides. The wrapper finds the XML
beside `env_wrapper.py`, independently of the current directory. Custom `--xml`
files must retain the named camera, bodies, guide sites, and angle parameter.

| XML setting | Default | Meaning |
| --- | --- | --- |
| `option timestep` | `0.002` | Physics timestep in seconds |
| slider `frictionloss` | `0.2` | Coulomb friction in N |
| slider `damping` | `1.0` | Viscous drag in N·s/m |
| hinge `frictionloss` | `0.0002` | Coulomb friction torque in N·m |
| hinge `damping` | `0.005` | Viscous damping in N·m·s/rad |
| custom `fall_angle_deg` | `15` | Angular termination threshold and guide angles |
| motor `ctrlrange` | `-100 100` | Command limits |
| motor `forcerange` | `-100 100` | Independent actuator force limits |
| motor `gear` | `1` | Makes commands and actuator force equal cart force in N |

Tune both actuator ranges together. Changing `gear` changes the conversion from
actuator force to joint force, and requires retuning the controller. The default
Gymnasium asset used `gear=100` and command limits ±3; this demo uses ±100 N.
The friction values are illustrative; calibrate masses, friction, and motor
limits against hardware measurements before drawing hardware conclusions.

`control_dt = frame_skip * model.opt.timestep`: 25 physics steps give 50 ms,
and 50 give 100 ms. `--control-dt` rejects intervals that cannot be represented
by an integer number of physics steps. The command is held constant over each
control interval; sensor noise, communication delay, and motor dynamics are
not modeled. XML edits take effect on the next run without rebuilding the image.

Observations are `[cart_position, pole_angle, cart_velocity, pole_angular_velocity]`.
The PD controller uses both cart and pole feedback and clips to the action
limits. Default gains are `0.36 150.7 3.17 56.47`. These weak gains allow growing
cart motion: the cart eventually reaches its ±1 m rail limit and the pole
crosses the angular boundary. A longer pole is not intrinsically faster to fall;
the deliberately weaker control produces the requested instability. The stronger
reference gains above can sustain balance. Neither controller performs swing-up.
Use `--pd-gains K_X K_THETA K_V K_OMEGA` to experiment.

## Rewards and episode endings

`CartPoleEnv(terminal_reward_only=True)` is the default. Healthy steps return
zero. A fall (`abs(pole_angle) > 15°` by default), or a nonfinite state, terminates
the episode and pays `upright_time * reward_per_second` once (default 1 point/s).
Upright time counts completed healthy control intervals, excluding the failing
interval. Its resolution is the control timestep. `reset()` clears the counters.

A time limit is a **truncation**, so a successful balanced run prints terminal
reward **0**, along with its full upright duration. It does not intentionally
drop the pole to collect a reward. Use `--dense-reward`, or
`terminal_reward_only=False` in Python, for Gymnasium's per-healthy-step reward.
The `info` dictionary exposes elapsed time, upright time, steps, and the terminal
reward and actual applied force. The wrapper replaces Gymnasium's stock 0.2 rad
health threshold with the XML angle. Cart travel is not a separate termination
condition; the XML provides slider joint limits at ±1 m.

## Rendering and dependencies

The Containerfile sets `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` before
Python imports, and `IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg` for video encoding.
No desktop display or GPU forwarding is needed. See Gymnasium's
[MuJoCo rendering documentation](https://gymnasium.farama.org/environments/mujoco/).

Rebuild the image after changing dependencies in `Containerfile`; project code
is mounted at runtime, so code edits need no rebuild. To refresh the base image
and dependencies, add `--pull=always --no-cache` to the build command. The build
installs current compatible packages; `installed-packages.txt` records the
versions used for the initial verified build.

## Verification results

Verified on this Mac through Podman with Linux `aarch64`, Python 3.11.18,
Gymnasium 1.4.0, MuJoCo 4.2.0, NumPy 2.4.6, and MoviePy 2.2.1:

- `run_demo.py --controller pd --record`: natural fall at 15.40 s, 308 steps,
  upright duration and terminal reward 15.35, peak pole angle 0.27509 rad.
- Host video `../videos/cartpole-pd-20261218-031336-897063-episode-0.mp4` includes
  the rectangular cart, tall pole and ball, moving angle guides, clock, and plots.
  H.264/yuv420p, 800×920, 20 fps, 309 frames, 15.45 s; every frame decoded
  without errors, and the dashboard was visually inspected.
- All five regression tests passed, including guide motion, angular limits,
  force saturation, dashboard reset, and stronger control at 50 ms and 100 ms.
  Rerun with `rl-py -m unittest -v test_cartpole.py`.

Video filenames use the container's UTC clock. These are checks of the supplied
model and controller, not a guarantee of stability after changing physics.
