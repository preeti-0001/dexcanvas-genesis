"""Feature extraction. Two feature sets, because contacts do not exist for a new object:

  base     object + task + subset indicator         available for ANY new object
  contact  base + demo contact features + subset     needs a demonstration (or a grasp
           contact/geometry metrics                  proposal) of that object

Everything returns plain ``dict[str, float]`` with stable names, so columns can be assembled
from any mix of sources and the exact column order is stored with the trained model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from ..analysis import finger_of  # noqa: F401  (re-exported for convenience)
from ..grasp.geometry_eval import GeometricMetrics
from ..grasp.importance import FingerImportance, record_finger_index
from ..model import FINGERS, Trajectory

N_RADIAL_BINS = 8


# ---------------------------------------------------------------------------
# object: point cloud, dimensions, shape
# ---------------------------------------------------------------------------
def sample_surface_points(mesh_path: Path, n: int = 2048, seed: int = 0) -> np.ndarray:
    """Uniform surface samples of the object mesh, object frame, metres."""
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts, dtype=np.float32)


def object_features(points: np.ndarray) -> dict[str, float]:
    """Pose-invariant geometry from a point cloud (N,3).

    dims:   PCA-aligned bounding-box extents e1>=e2>=e3 and their ratios
    shape:  convex-hull volume/area, sphericity, linearity, planarity, radial distance stats
    cloud:  normalised histogram of distance-to-centroid (a rotation-invariant cloud descriptor)
    """
    P = np.asarray(points, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 10:
        raise ValueError(f"need an (N>=10, 3) point cloud, got {P.shape}")
    c = P - P.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(c.T))
    evals, evecs = np.maximum(evals[::-1], 1e-12), evecs[:, ::-1]
    proj = c @ evecs
    e = np.sort(proj.max(axis=0) - proj.min(axis=0))[::-1]            # e1 >= e2 >= e3

    try:
        hull = ConvexHull(P)
        vol, area = float(hull.volume), float(hull.area)
    except Exception:  # noqa: BLE001 - degenerate (planar/collinear) clouds
        vol, area = 0.0, float(e[0] * e[1] * 2)
    sphericity = (np.pi ** (1 / 3)) * (6 * vol) ** (2 / 3) / area if area > 0 else 0.0

    r = np.linalg.norm(c, axis=1)
    hist, _ = np.histogram(r / max(r.max(), 1e-9), bins=N_RADIAL_BINS, range=(0, 1))
    hist = hist / hist.sum()

    out = {
        "o_e1": e[0], "o_e2": e[1], "o_e3": e[2],
        "o_ratio21": e[1] / e[0], "o_ratio31": e[2] / e[0],
        "o_hull_volume": vol, "o_hull_area": area, "o_sphericity": float(sphericity),
        "o_linearity": float((evals[0] - evals[1]) / evals[0]),
        "o_planarity": float((evals[1] - evals[2]) / evals[0]),
        "o_r_mean": float(r.mean()), "o_r_max": float(r.max()), "o_r_std": float(r.std()),
    }
    out.update({f"o_rhist{i}": float(h) for i, h in enumerate(hist)})
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# task
# ---------------------------------------------------------------------------
def task_features(lift_m: float, transport_m: float, friction: float,
                  action_label: str | None, action_vocab: list[str]) -> dict[str, float]:
    code = action_vocab.index(action_label) if action_label in action_vocab else -1
    return {"k_lift_m": float(lift_m), "k_transport_m": float(transport_m),
            "k_friction": float(friction), "k_action_code": float(code)}


# ---------------------------------------------------------------------------
# contacts (needs a demonstration)
# ---------------------------------------------------------------------------
def contact_features(t: Trajectory, imp: FingerImportance) -> dict[str, float]:
    """Per-finger area/uniqueness/persistence/force share, plus global contact descriptors."""
    c = t.contacts
    fidx = record_finger_index(c)
    mag = np.linalg.norm(c.force_world, axis=1) if c.num_records else np.zeros(0)
    force = {f: float(mag[fidx == i].sum()) for i, f in enumerate(FINGERS)}
    total = max(sum(force.values()), 1e-9)

    out: dict[str, float] = {}
    for f in FINGERS:
        used = f in imp.fingers
        out[f"c_area_{f}"] = imp.area[f] if used else 0.0
        out[f"c_unique_{f}"] = imp.unique[f] if used else 0.0
        out[f"c_persist_{f}"] = imp.persist[f] if used else 0.0
        out[f"c_overlap_{f}"] = imp.overlap[f] if used else 0.0
        out[f"c_force_share_{f}"] = force[f] / total
    share = np.array([force[f] / total for f in FINGERS])
    nz = share[share > 0]
    out["c_force_entropy"] = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
    out["c_n_fingers_used"] = float(len(imp.fingers))
    out["c_contact_frame_frac"] = float(np.mean(np.diff(c.frame_ptr) > 0)) if t.num_frames else 0.0
    out["c_peak_force_n"] = float(mag.max()) if len(mag) else 0.0
    out["c_mean_points_per_record"] = float(np.diff(c.point_ptr).mean()) if c.num_records else 0.0
    return out


# ---------------------------------------------------------------------------
# subset
# ---------------------------------------------------------------------------
def subset_base_features(fingers: tuple[str, ...]) -> dict[str, float]:
    out = {f"s_has_{f}": float(f in fingers) for f in FINGERS}
    out["s_n"] = float(len(fingers))
    return out


def subset_contact_features(fingers: tuple[str, ...], imp: FingerImportance,
                            geo: GeometricMetrics, force_share: dict[str, float]) -> dict[str, float]:
    sc = [imp.score.get(f, 0.0) for f in fingers]
    return {
        "s_importance_sum": float(np.sum(sc)), "s_importance_min": float(np.min(sc)),
        "s_importance_mean": float(np.mean(sc)),
        "s_force_share": float(sum(force_share.get(f, 0.0) for f in fingers)),
        "s_geo_coverage": geo.coverage, "s_geo_opposition": geo.opposition,
        "s_geo_force_balance": geo.force_balance, "s_geo_torque_balance": geo.torque_balance,
        "s_geo_persistence": geo.persistence,
    }


def force_shares(t: Trajectory) -> dict[str, float]:
    c = t.contacts
    fidx = record_finger_index(c)
    mag = np.linalg.norm(c.force_world, axis=1) if c.num_records else np.zeros(0)
    tot = max(float(mag[fidx >= 0].sum()), 1e-9)
    return {f: float(mag[fidx == i].sum()) / tot for i, f in enumerate(FINGERS)}


def is_base_column(name: str) -> bool:
    """Columns allowed in the deployable ('base') feature set."""
    return name.startswith(("o_", "k_", "s_has_")) or name == "s_n"
