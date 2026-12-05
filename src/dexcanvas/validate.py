"""Data-level sanity checks (pure numpy/scipy, no simulator needed).

These catch frame, unit and synchronisation problems *before* blaming the
renderer. Simulator-side checks (FK vs recorded keypoints) live in
``replay/genesis_replay.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .model import Trajectory


@dataclass
class Check:
    name: str
    ok: bool | None   # None = informational (no pass/fail threshold is known)
    detail: str

    def __str__(self) -> str:
        tag = {True: "PASS", False: "WARN", None: "INFO"}[self.ok]
        return f"[{tag}] {self.name}: {self.detail}"


def check_trajectory(t: Trajectory) -> list[Check]:
    out: list[Check] = []
    ts = t.timestamps_s
    dts = np.diff(ts)

    out.append(Check("timestamps strictly increasing", bool(np.all(dts > 0)),
                     f"{len(ts)} frames, duration {t.duration_s:.2f} s"))
    med = float(np.median(dts))
    jitter = float(np.max(np.abs(dts - med)) / med)
    out.append(Check("frame-rate consistency", jitter < 0.5,
                     f"median dt {med * 1e3:.3f} ms ({1 / med:.1f} Hz), stored {t.frame_rate_hz:.1f} Hz, "
                     f"max deviation {jitter * 100:.0f}% of dt"))

    for name in ("hand_pos", "hand_rotvec", "mano_pose", "joint_positions", "urdf_dof",
                 "urdf_dof_target", "object_pos", "object_rotvec"):
        a = getattr(t, name)
        if not np.all(np.isfinite(a)):
            out.append(Check(f"finite {name}", False, "NaN/inf present"))

    # URDF floating-base translation should agree with the recorded wrist position
    base_err = np.linalg.norm(t.urdf_dof[:, :3] - t.hand_pos, axis=1)
    out.append(Check("urdf_dof[:3] vs global_position_world_m", None,
                     f"mean {base_err.mean() * 1e3:.2f} mm, max {base_err.max() * 1e3:.2f} mm "
                     "(a constant offset means the URDF root is not the wrist origin)"))

    # Tracking: recorded keypoints should stay within a hand-sized radius of the wrist
    reach = np.linalg.norm(t.joint_positions - t.hand_pos[:, None, :], axis=2)
    out.append(Check("keypoints within hand-sized radius of wrist", bool(reach.max() < 0.3),
                     f"max wrist-to-keypoint distance {reach.max() * 100:.1f} cm"))

    disp = np.linalg.norm(t.object_pos - t.object_pos[0], axis=1).max()
    out.append(Check("object motion", None, f"max displacement from start {disp * 100:.1f} cm"))

    c = t.contacts
    out.append(Check("contacts", None,
                     f"{c.num_records} records, {len(c.points)} points, "
                     f"{int(np.sum(np.diff(c.frame_ptr) > 0))}/{t.num_frames} frames in contact, "
                     f"point field '{c.point_key}'"))
    return out


def check_contacts_on_mesh(t: Trajectory, mesh_path: Path, tol_m: float = 0.01,
                           samples: int = 60_000, max_points: int = 3000) -> Check:
    """Contact points should lie on/near the object surface once mapped into the object frame.

    This is the strongest single test of the world frame + object pose convention: if
    the mesh origin or rotation convention were wrong, distances would be centimetres.
    """
    import trimesh

    c = t.contacts
    if len(c.points) == 0:
        return Check("contact points on object surface", None, "trajectory has no contact points")

    mesh = trimesh.load(mesh_path, force="mesh")
    tree = cKDTree(mesh.sample(samples))

    idx = np.linspace(0, len(c.points) - 1, min(len(c.points), max_points)).astype(int)
    frames = c.point_frames()[idx]
    rot = Rotation.from_rotvec(t.object_rotvec[frames])
    p_obj = rot.inv().apply(c.points[idx] - t.object_pos[frames])
    d, _ = tree.query(p_obj)
    med, p95 = float(np.median(d)), float(np.percentile(d, 95))
    return Check("contact points on object surface", med < tol_m,
                 f"median {med * 1e3:.1f} mm, 95th pct {p95 * 1e3:.1f} mm to sampled mesh surface "
                 f"(tolerance {tol_m * 1e3:.0f} mm)")
