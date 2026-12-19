"""Extract a plant image halfway through a recorded simulation and its CSV."""

import argparse
import csv
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'demo_cartpole': 'cartpole-pd-*-episode-0.mp4',
    'demo_cartpole2x': 'cartpole2x-balance-*-episode-0.mp4',
    'demo_linefollower': 'linefollower-*-episode-0.mp4',
    'demo_invpendulum': 'invPendulum-pd-*-episode-0.mp4',
}


def extract(demo, video=None):
    if video is None:
        candidates = list((ROOT / 'videos').glob(PATTERNS[demo]))
        if not candidates:
            raise FileNotFoundError(f'{demo}: first run run_demo.py --record')
        video = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    video = video.resolve()
    trace = video.with_name(video.name.removesuffix('-episode-0.mp4') + '.csv')
    with trace.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    times = [float(row['time_s']) for row in rows]
    midpoint = (times[0] + times[-1]) / 2
    index = min(range(len(times)), key=lambda i: abs(times[i] - midpoint))
    probe = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames,height', '-of', 'json', str(video),
    ], check=True, text=True, capture_output=True)
    stream = json.loads(probe.stdout)['streams'][0]
    if int(stream['nb_frames']) != len(rows):
        raise ValueError(f'{video}: video frame count differs from CSV sample count')
    # Keep the plots above the cart-poles and the entire animation, trimming
    # only the time series. The other demos keep their original 600 px view.
    series_height = {'demo_cartpole': 600, 'demo_cartpole2x': 480}
    height = int(stream['height'])
    preview_height = height - series_height[demo] if demo in series_height else 600
    if min(height, preview_height) < 600 or len(rows) < 3:
        raise ValueError(f'{video}: expected a complete dashboard recording')
    output = ROOT / demo / 'assets' / 'plant.png'
    output.parent.mkdir(exist_ok=True)
    subprocess.run([
        'ffmpeg', '-v', 'error', '-y', '-i', str(video),
        '-vf', f'select=eq(n\\,{index}),crop=iw:{preview_height}:0:0',
        '-frames:v', '1', '-update', '1', str(output),
    ], check=True)
    print(f'{demo}: t={times[index]:.3f} s / {times[-1]:.3f} s; {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', choices=PATTERNS)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    if args.video and not args.demo:
        parser.error('--video requires --demo')
    for demo in [args.demo] if args.demo else PATTERNS:
        extract(demo, args.video)
