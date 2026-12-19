"""A smooth closed painted line shared by rendering and optical sensing."""

import numpy as np


class Track:
    def __init__(self, width=.06, samples=600):
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Track width must be positive")
        self.width = width
        t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
        radius = 1.25 + .14 * np.cos(6 * t)
        self.points = np.column_stack([1.15 * radius * np.cos(t),
                                       .90 * radius * np.sin(t)])
        # Join the two upper turning points where the curve is horizontal.
        # Keep the original x coordinates and start indices around the loop.
        top = samples // 4
        y = self.points[:, 1]
        right = np.argmax(y[:top])
        left = top + np.argmax(y[top:])
        y[right:left + 1] = y.max()

        self.segments = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.starts = np.r_[0, np.cumsum(self.lengths[:-1])]
        self.length = float(self.lengths.sum())

    def nearest(self, xy):
        xy = np.asarray(xy)
        offset = xy - self.points
        fraction = np.clip(np.sum(offset * self.segments, axis=1) / self.lengths**2, 0, 1)
        projected = self.points + fraction[:, None] * self.segments
        distances = np.linalg.norm(xy - projected, axis=1)
        index = int(np.argmin(distances))
        tangent = self.segments[index] / self.lengths[index]
        delta = xy - projected[index]
        signed_distance = tangent[0] * delta[1] - tangent[1] * delta[0]
        progress = self.starts[index] + fraction[index] * self.lengths[index]
        return float(distances[index]), float(signed_distance), float(progress)

    def reflectance(self, xy):
        # Nine-point optical footprint, with a smooth 3 mm paint edge.
        offsets = np.array([[0, 0], [.006, 0], [-.006, 0], [0, .006], [0, -.006],
                            [.004, .004], [.004, -.004], [-.004, .004], [-.004, -.004]])
        distances = np.array([self.nearest(np.asarray(xy) + offset)[0] for offset in offsets])
        black_fraction = 1 / (1 + np.exp(np.clip((distances - self.width / 2) / .003, -60, 60)))
        return float(.92 - .84 * black_fraction.mean())

    def xml(self):
        # Thin noncolliding boxes represent paint, not raised obstacles.
        lines = ["<mujocoinclude>"]
        for start, delta, length in zip(self.points, self.segments, self.lengths):
            center = start + delta / 2
            yaw = np.arctan2(delta[1], delta[0])
            lines.append(f'<geom type="box" pos="{center[0]} {center[1]} 0.0003" '
                         f'euler="0 0 {yaw}" size="{length / 2 + .0003} {self.width / 2} 0.0002" '
                         'contype="0" conaffinity="0" rgba="0.045 0.045 0.045 1"/>')
        lines.append("</mujocoinclude>")
        return "\n".join(lines).encode()
