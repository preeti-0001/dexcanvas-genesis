"""Stage 1: how much does each finger matter?

Four criteria per finger, all computed from the recorded contact records:

  area        time-integrated number of contact points (point density is the only area
              information the release provides, so point count is the area proxy),
              normalised by the largest finger
  unique      fraction of the finger's contact points (in the OBJECT frame, so object
              motion cancels) farther than ``unique_radius_m`` from every other
              contact point (other fingers and palm)  -> spatial uniqueness
  persist     fraction of all contact frames in which the finger is in contact
  overlap     mean, over the finger's own active frames, of the fraction of the other
              candidate fingers that are active too  -> temporal redundancy

importance = weighted mean of [area, unique, persist, 1 - overlap]. Low importance =
low unique contribution + high spatial/temporal redundancy = removed first.
Weights and the 1.5 cm radius are defaults to tune, not values from the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..analysis import finger_of
from ..model import FINGERS, Contacts, Trajectory


def record_finger_index(c: Contacts) -> np.ndarray:
    """Finger index (into FINGERS) per contact record; -1 for palm / non-finger links."""
    return np.array([FINGERS.index(f) if (f := finger_of(n)) else -1 for n in c.joint_name], dtype=int)


@dataclass
class ImportanceParams:
    unique_radius_m: float = 0.015
    min_force_n: float = 0.0     # records below this force are ignored
    weights: dict = field(default_factory=lambda: {"area": 0.25, "unique": 0.25,
                                                   "persist": 0.25, "overlap": 0.25})


@dataclass
class FingerImportance:
    fingers: tuple[str, ...]     # fingers that ever touch the object, canonical order
    area: dict[str, float]
    unique: dict[str, float]
    persist: dict[str, float]
    overlap: dict[str, float]
    score: dict[str, float]

    @property
    def removal_order(self) -> list[str]:
        """Most expendable first."""
        return sorted(self.fingers, key=lambda f: self.score[f])

    def table(self) -> str:
        rows = ["finger   area  unique persist overlap | importance"]
        for f in sorted(self.fingers, key=lambda f: -self.score[f]):
            rows.append(f"{f:<8} {self.area[f]:5.2f} {self.unique[f]:6.2f} {self.persist[f]:7.2f} "
                        f"{self.overlap[f]:7.2f} | {self.score[f]:.3f}")
        return "\n".join(rows)


def compute_importance(t: Trajectory, p: ImportanceParams | None = None) -> FingerImportance:
    p = p or ImportanceParams()
    c = t.contacts
    fidx = record_finger_index(c)
    frames = c.record_frames()
    keep = np.linalg.norm(c.force_world, axis=1) >= p.min_force_n if c.num_records else np.zeros(0, bool)

    used = [i for i in range(len(FINGERS)) if np.any((fidx == i) & keep)]
    if not used:
        raise ValueError("trajectory has no finger contacts; nothing to analyse")

    T = t.num_frames
    active = np.zeros((T, len(FINGERS)), dtype=bool)
    m = keep & (fidx >= 0)
    active[frames[m], fidx[m]] = True
    contact_frame = np.zeros(T, dtype=bool)
    contact_frame[frames[keep]] = True
    n_cf = max(int(contact_frame.sum()), 1)

    npts = np.diff(c.point_ptr)
    area_raw = {i: float(npts[(fidx == i) & keep].sum()) for i in used}
    max_area = max(max(area_raw.values()), 1.0)

    # contact points in the object frame (removes object motion)
    prec = np.repeat(np.arange(c.num_records), npts)
    pf = c.point_frames()
    if len(c.points):
        rot = Rotation.from_rotvec(t.object_rotvec[pf])
        p_obj = rot.inv().apply(c.points - t.object_pos[pf])
    else:
        p_obj = np.zeros((0, 3))
    pkeep, pfinger = keep[prec], fidx[prec]

    out = {k: {} for k in ("area", "unique", "persist", "overlap", "score")}
    denom = max(len(used) - 1, 1)
    for i in used:
        f = FINGERS[i]
        mine = p_obj[(pfinger == i) & pkeep]
        others = p_obj[(pfinger != i) & pkeep]
        if len(mine) == 0:
            uniq = 0.0
        elif len(others) == 0:
            uniq = 1.0
        else:
            d, _ = cKDTree(others).query(mine)
            uniq = float(np.mean(d > p.unique_radius_m))
        n_other = active[:, used].sum(axis=1) - active[:, i]
        ov = float(np.mean(n_other[active[:, i]] / denom)) if len(used) > 1 else 0.0

        out["area"][f] = area_raw[i] / max_area
        out["unique"][f] = uniq
        out["persist"][f] = float(active[:, i].sum() / n_cf)
        out["overlap"][f] = ov
        w = p.weights
        out["score"][f] = (w["area"] * out["area"][f] + w["unique"] * uniq
                           + w["persist"] * out["persist"][f] + w["overlap"] * (1.0 - ov)) / sum(w.values())

    return FingerImportance(fingers=tuple(FINGERS[i] for i in used), **out)
