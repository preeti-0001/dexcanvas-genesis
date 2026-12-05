"""Rotation helpers and the timestamp-driven playback clock."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def rotvec_to_quat_wxyz(rotvec: np.ndarray) -> np.ndarray:
    """Axis-angle (rad) -> quaternion in Genesis order (w, x, y, z)."""
    q = Rotation.from_rotvec(np.atleast_2d(rotvec)).as_quat()  # scipy: x, y, z, w
    return np.concatenate([q[:, 3:], q[:, :3]], axis=1).astype(np.float32)


def rotation_angle_between(rv_a: np.ndarray, rv_b: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) between two batches of rotation vectors."""
    ra, rb = Rotation.from_rotvec(rv_a), Rotation.from_rotvec(rv_b)
    return (ra.inv() * rb).magnitude()


class PlaybackClock:
    """Maps wall-clock seconds to a frame index using the recorded timestamps.

    ``timestamps_s`` is authoritative (``frame_rate_hz`` is only its median
    interval), so playback never assumes a fixed frame rate.
    """

    def __init__(self, timestamps_s: np.ndarray, speed: float = 1.0,
                 start: int = 0, end: int | None = None, loop: bool = False):
        ts = np.asarray(timestamps_s, dtype=np.float64)
        end = len(ts) if end is None else min(end, len(ts))
        if not (0 <= start < end):
            raise ValueError(f"bad frame range [{start}, {end}) for {len(ts)} frames")
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.ts, self.start, self.end = ts, start, end
        self.speed, self.loop = speed, loop
        self.t0 = ts[start]
        self.span = ts[end - 1] - ts[start]  # simulated seconds covered

    @property
    def wall_duration(self) -> float:
        return self.span / self.speed

    def frame_at(self, wall_s: float) -> int | None:
        """Frame to show ``wall_s`` seconds after playback began; None once finished."""
        sim_t = wall_s * self.speed
        if sim_t > self.span:
            if not self.loop:
                return None
            sim_t = sim_t % self.span if self.span > 0 else 0.0
        k = int(np.searchsorted(self.ts[self.start:self.end], self.t0 + sim_t, side="right")) - 1
        return self.start + max(k, 0)

    def frames_for_fps(self, fps: float) -> list[int]:
        """Frame indices to render for a fixed-fps video of the whole range."""
        n = int(np.floor(self.wall_duration * fps)) + 1
        return [self.frame_at(i / fps) or self.start for i in range(n)]
