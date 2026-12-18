"""Render the motor/pendulum plant for the README using its actual MuJoCo model."""

from pathlib import Path
from PIL import Image

from dashboard import PlotDashboard
from env_wrapper import MotorPendulumEnv


if __name__ == '__main__':
    env = PlotDashboard(MotorPendulumEnv(initial_angle_deg=0, reset_noise=0,
                                        response_delay=.09, delay_ramp_rate=.02), duration=15)
    try:
        env.reset(seed=7)
        output = Path(__file__).resolve().parent / 'assets' / 'plant.png'
        output.parent.mkdir(exist_ok=True)
        Image.fromarray(env.render()[:600]).save(output)
        print(output)
    finally:
        env.close()
