"""Contact analysis hooks: the starting point for minimum-finger grasp research.

Kept deliberately small. ``finger_activity`` turns the per-link contact records
into a [T, 5] finger-by-frame table that later work (minimum finger subsets,
force closure, retargeting targets) can build on.
"""

from __future__ import annotations

import re

import numpy as np

from .model import FINGERS, Trajectory

_FINGER_RE = re.compile("|".join(FINGERS))


def finger_of(joint_name: str) -> str | None:
    """'index4' -> 'index', 'thumb3' -> 'thumb', 'palm' -> None."""
    m = _FINGER_RE.search(joint_name.lower())
    return m.group(0) if m else None


def finger_activity(t: Trajectory, min_force_n: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (active [T,5] bool, force [T,5] float32 summed |F| in newtons)."""
    c = t.contacts
    force = np.zeros((t.num_frames, len(FINGERS)), dtype=np.float32)
    frames = c.record_frames()
    mag = np.linalg.norm(c.force_world, axis=1)
    for r, name in enumerate(c.joint_name):
        f = finger_of(name)
        if f is not None:
            force[frames[r], FINGERS.index(f)] += mag[r]
    return force > min_force_n, force


def grasp_summary(t: Trajectory, min_force_n: float = 0.1) -> dict:
    active, force = finger_activity(t, min_force_n)
    n_active = active.sum(axis=1)
    in_contact = n_active > 0
    used = [f for i, f in enumerate(FINGERS) if active[:, i].any()]
    return {
        "frames_in_contact": int(in_contact.sum()),
        "fingers_ever_used": used,
        "max_simultaneous_fingers": int(n_active.max()) if len(n_active) else 0,
        "fingers_per_frame_hist": np.bincount(n_active, minlength=len(FINGERS) + 1).tolist(),
        "peak_force_n_per_finger": dict(zip(FINGERS, force.max(axis=0).round(3).tolist())),
    }
