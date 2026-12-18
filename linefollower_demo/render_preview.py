"""Render the README's track overview and close-up using the real MuJoCo plant."""

from pathlib import Path
from PIL import Image

from dashboard import PlotDashboard
from env_wrapper import LineFollowerEnv


if __name__ == '__main__':
    env = PlotDashboard(LineFollowerEnv(sensor_noise=0), duration=60)
    try:
        env.reset(seed=7)
        image = env.render()[:600]  # Plant views, without empty time-series plots.
        output = Path(__file__).resolve().parent / 'assets' / 'plant.png'
        output.parent.mkdir(exist_ok=True)
        Image.fromarray(image).save(output)
        print(output)
    finally:
        env.close()
