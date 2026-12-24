# MuJoCo control experiments

Four plants share the versioned Podman image **`rl-mujoco:1.0.0`**.
Python and rendering dependencies run inside Linux; no Python RL packages
are installed on macOS.

| Demo | Plant |
| --- | --- |
| [demo_cartpole](demo_cartpole/README.md) | Force-limited cart drive, tall pole, noisy angle feedback and delays |
| [demo_cartpole2x](demo_cartpole2x/README.md) | Two passive pendulum hinges above a driven cart |
| [demo_linefollower](demo_linefollower/README.md) | Two optical sensors and independent wheel P controllers |
| [demo_invpendulum](demo_invpendulum/README.md) | Motor-shaft pendulum with capped current, noise and delays |

Each recording includes a compact trajectory plot on the right. The horizontal
axis shows the input and the vertical axis shows the response. Gold marks the
latest sample. All four dashboards use the shared implementation in
[demo_cartpole/trajectory.py](demo_cartpole/trajectory.py).

Build once from the repository root:

```sh
podman build --platform linux/arm64 -t rl-mujoco:1.0.0 -f container/Dockerfile container
source ./container/rl-py.sh
cd demo_cartpole
rl-py run_demo.py --record
open ../videos/cartpole-*.mp4
```

See [container/README.md](container/README.md) for the software stack, VM share
requirements, rebuilding, and using `rl-py` from any directory under
`~/shared_volumes`. Each demo README contains one frame from the middle of its
default simulation. Source and preview PNGs are tracked; the shared sibling
`videos/` directory contains local MP4/CSV outputs and is ignored by Git.
