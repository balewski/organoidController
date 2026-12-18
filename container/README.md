# Shared simulation image: rl-mujoco:1.0.0

All four `demo_*` directories use this image. This directory is the only image
build source; each demo's `rl-py.sh` links to the shared helper here.

## Software stack

On the Mac, install **Podman**, **Git**, and use zsh or bash. Follow the
[Podman macOS installation guide](https://podman.io/docs/installation).
Podman runs a Linux VM on macOS. An Apple Silicon Mac builds/runs the native `linux/arm64` image.
Python RL packages, X11, and a GPU are not required on the host.

| In the container | Purpose |
| --- | --- |
| Python 3.11, Debian slim base | Python runtime |
| Gymnasium 1.4.0 with MuJoCo extras | Environment and recording interfaces |
| MuJoCo 4.2.0 | Rigid-body physics |
| NumPy 2.4.6 | Controllers and state estimation |
| MoviePy 2.2.1, Pillow 11.3.0 | Video encoding interface and dashboards |
| `libosmesa6`, `libgl1`, `libglib2.0-0` | Headless software rendering |
| FFmpeg / FFprobe | MP4 encoding, decoding and preview extraction |
| DejaVu fonts | Dashboard labels |

`requirements.txt` pins the Python stack, including transitive dependencies,
to the versions used for verification. The Dockerfile sets `MUJOCO_GL=osmesa`,
`PYOPENGL_PLATFORM=osmesa`, and `IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg`.
The base image tag and Debian packages can receive updates, so rebuilding
does not promise a byte-identical image.

## Podman machine and shared directory

```sh
podman --version
podman machine list
```

If the existing machine is stopped, use `podman machine start`. For a **new
installation with no machine**, initialize it with the host directory shared
at the VM path used by the helper:

```sh
mkdir -p "$HOME/shared_volumes"
podman machine init --cpus 4 --memory 8192 --volume "$HOME/shared_volumes:/shared_volumes"
podman machine start
```

See the [machine initialization options](https://docs.podman.io/en/latest/markdown/podman-machine-init.1.html)
for custom volume mappings.

The current Mac already has this share and a running VM. Leave that VM and
its other containers running. Keep this checkout under `~/shared_volumes`.
For a fresh VM, the example allocates 8 GiB because video recording buffers
frames in memory; long recordings can need more than the default VM memory.
The helper translates that host prefix to `/shared_volumes` inside the VM;
it rejects directories outside the share. It mounts the enclosing Git
repository at `/work`, preserving sibling `videos/` access. Outside Git it
mounts the current directory instead.

## Build and verify

From the repository root:

```sh
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f container/Dockerfile container
podman image inspect rl-mujoco:1.0.0 --format '{{.Architecture}}'
podman run --rm rl-mujoco:1.0.0 python -m pip check
```

From `container/`, the equivalent build is:

```sh
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f Dockerfile .
```

The build context is only this directory: demo code and videos are mounted at
runtime, not baked into the image. XML or Python demo edits need no rebuild.
For a new stack release, choose a new explicit tag (for example `1.0.1`),
update the Dockerfile version label, the tag in `rl-py.sh`, and the documented
build commands. All demo helper links then use that release. The helper uses
`--pull=never`, so build the named image locally before running it.

## Run from any directory within the share

Source the helper once in your shell (or add this line to `~/.zshrc`):

```sh
source /Users/balewski/shared_volumes/2026_organoidController/container/rl-py.sh
```

Then, for example:

```sh
cd /Users/balewski/shared_volumes/2026_organoidController/demo_invpendulum
rl-py run_demo.py --controller pd --record
open ../videos/invPendulum-*.mp4
```

From any demo directory, `source ./rl-py.sh` is equivalent. The helper launches
a disposable container, runs `python` with your arguments, and removes the
container afterward. Files written through the mount remain on the Mac.

Run all existing checks from the repository root after sourcing the helper:

```sh
for demo in demo_cartpole demo_cartpole2x demo_linefollower demo_invpendulum; do
  (cd "$demo" && rl-py -m unittest discover -v) || break
done
```

## README images and local recordings

Record a default run in each demo with `rl-py run_demo.py --record`. Then,
from the repository root, extract the middle frame of all four recordings:

```sh
rl-py container/render_preview.py
```

The script selects the newest matching default-controller recording and its
CSV, locates the sample closest to half the simulated duration, and extracts
the top 600 pixels (plant view, inset where present, and clock). It writes one
`assets/plant.png` per demo. Use `--demo demo_cartpole` to update just one,
or add `--video /work/videos/your-recording.mp4` to select a specific run.
Record with the default settings to reproduce the documentation examples.

The repository's `.gitignore` excludes the shared `videos/` directory in
every clone. Only the four selected static PNGs are committed to GitHub.

Verified with `rl-mujoco:1.0.0` on ARM64: all 44 demo tests passed, and all four
default runs produced MP4s that decoded completely. Their simulated durations
were 14.402 s (cart-pole), 5.850 s (double pendulum), 38.450 s (line follower),
and 15.444 s (motor pendulum). Each demo README contains exactly one midpoint
plant image from those runs.
