"""Gymnasium recording with exact frame counts for short scientific traces."""

import gc
from pathlib import Path

from gymnasium.wrappers import RecordVideo
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
import numpy as np


class ExactFrameRecordVideo(RecordVideo):
    """Keep RecordVideo capture/trigger behavior, correcting encoder duration.

    MoviePy sums 1/fps per frame, then floors duration*fps when writing. Floating
    point accumulation can drop the last frame (118 frames at 20 fps is one
    example). Set duration from the integer frame count, with one ULP of margin.
    NumPy promotion can also round MoviePy's frame starts to float32, repeating
    or skipping frames. Replace those starts with float64 boundaries. Neither
    correction adds a frame or changes the simulated timestamps.
    """

    def stop_recording(self):
        if not self.recorded_frames:
            return super().stop_recording()
        assert self.recording
        duration = np.nextafter(len(self.recorded_frames) / self.frames_per_sec, np.inf)
        clip = ImageSequenceClip(self.recorded_frames, fps=self.frames_per_sec)
        clip.images_starts = [np.nextafter(i / self.frames_per_sec, -np.inf)
                              for i in range(len(self.recorded_frames))]
        clip = clip.with_duration(duration)
        try:
            clip.write_videofile(str(Path(self.video_folder) / f"{self._video_name}.mp4"),
                                 logger=None if self.disable_logger else "bar")
        finally:
            clip.close()
        self.recorded_frames = []
        self.recording = False
        self._video_name = None
        if self.gc_trigger and self.gc_trigger(self.episode_id):
            gc.collect()
