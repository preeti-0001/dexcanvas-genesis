"""Stage 2: generate reduced-finger configurations and score their geometric stability.

All five metrics are *proxies* computed from the recorded contact records of the fingers a
configuration keeps (palm / non-finger contacts are never removed). They are evaluated
over the frames where the ORIGINAL grasp has contact, so losing contact costs score.

  coverage        retained contact points / all original contact points
  opposition      per frame, best pair of retained contacts with opposed force directions
                  (-f_i . f_j, clipped to [0,1]); the sign convention of the recorded
                  force cancels in the product. One retained contact -> 0.
  force_balance   1 - |sum F| / sum |F|          (1 = forces cancel, no net push)
  torque_balance  1 - |sum r x F| / sum |r x F|  about the object-frame origin
                  (the mesh origin is NOT guaranteed to be the centre of mass)
  persistence     fraction of original contact frames with >= 2 retained contacts

Gravity and friction are not modelled here; that is what the Genesis stage is for.
Default thresholds are starting points to tune, not values from the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..model import FINGERS, Trajectory
from .importance import FingerImportance, record_finger_index


@dataclass
class GeoThresholds:
    coverage: float = 0.4
    opposition: float = 0.5
    force_balance: float = 0.5
    torque_balance: float = 0.5
    persistence: float = 0.8


@dataclass
class GeometricMetrics:
    coverage: float
    opposition: float
    force_balance: float
    torque_balance: float
    persistence: float

    @property
    def score(self) -> float:
        return float(np.mean([self.coverage, self.opposition, self.force_balance,
                              self.torque_balance, self.persistence]))

    def passes(self, thr: GeoThresholds) -> bool:
        return (self.coverage >= thr.coverage and self.opposition >= thr.opposition
                and self.force_balance >= thr.force_balance
                and self.torque_balance >= thr.torque_balance
                and self.persistence >= thr.persistence)


def generate_configs(imp: FingerImportance) -> list[tuple[str, ...]]:
    """Every non-empty subset of the fingers that touch the object, smallest first.

    Within a size, configurations that keep the most important fingers come first, so the
    search tries the most promising reduced grasps before the unlikely ones.
    """
    base = [f for f in FINGERS if f in imp.fingers]
    subsets = [c for k in range(1, len(base) + 1) for c in combinations(base, k)]
    return sorted(subsets, key=lambda c: (len(c), -sum(imp.score[f] for f in c)))


class GeometryContext:
    """Per-record arrays prepared once, then reused for every configuration."""

    def __init__(self, t: Trajectory):
        c = t.contacts
        self.frame_ptr = c.frame_ptr
        self.fidx = record_finger_index(c)
        self.force = c.force_world.astype(np.float64)
        n = np.linalg.norm(self.force, axis=1, keepdims=True)
        self.unit = np.where(n > 1e-6, self.force / np.maximum(n, 1e-12), 0.0)
        self.npts = np.diff(c.point_ptr)

        frames = c.record_frames()
        cen = np.full((c.num_records, 3), np.nan)
        for r in range(c.num_records):
            pts = c.points_of(r)
            if len(pts):
                cen[r] = pts.mean(axis=0)
        bad = np.isnan(cen).any(axis=1)
        cen[bad] = t.object_pos[frames[bad]]            # no points -> zero lever arm
        self.rel = cen - t.object_pos[frames]            # lever arm from object origin, world axes
        self.contact_frames = np.flatnonzero(np.diff(c.frame_ptr) > 0)
        self.total_pts = max(int(self.npts.sum()), 1)

    def evaluate(self, fingers: tuple[str, ...]) -> GeometricMetrics:
        sel = np.array([FINGERS.index(f) for f in fingers], dtype=int)
        keep = (self.fidx < 0) | np.isin(self.fidx, sel)
        opp, fb, tb, supported = [], [], [], 0

        for t in self.contact_frames:
            rs = np.arange(self.frame_ptr[t], self.frame_ptr[t + 1])
            rs = rs[keep[rs]]
            if len(rs) < 2:                      # nothing that can pinch or oppose
                opp.append(0.0); fb.append(0.0); tb.append(0.0)
                continue
            supported += 1
            F = self.force[rs]
            mag = np.linalg.norm(F, axis=1).sum()
            fb.append(max(0.0, 1.0 - np.linalg.norm(F.sum(axis=0)) / mag) if mag > 1e-9 else 0.0)

            tau = np.cross(self.rel[rs], F)
            tmag = np.linalg.norm(tau, axis=1).sum()
            tb.append(max(0.0, 1.0 - np.linalg.norm(tau.sum(axis=0)) / tmag) if tmag > 1e-9 else 1.0)

            u = self.unit[rs]
            valid = np.linalg.norm(u, axis=1) > 0
            G = -(u @ u.T)
            G[~valid, :] = -np.inf; G[:, ~valid] = -np.inf
            np.fill_diagonal(G, -np.inf)
            best = G.max()
            opp.append(float(np.clip(best, 0.0, 1.0)) if np.isfinite(best) else 0.0)

        n = max(len(self.contact_frames), 1)
        kept_pts = int(self.npts[keep].sum())
        return GeometricMetrics(
            coverage=kept_pts / self.total_pts,
            opposition=float(np.mean(opp)) if opp else 0.0,
            force_balance=float(np.mean(fb)) if fb else 0.0,
            torque_balance=float(np.mean(tb)) if tb else 0.0,
            persistence=supported / n,
        )


def evaluate_geometry(t: Trajectory, fingers: tuple[str, ...]) -> GeometricMetrics:
    return GeometryContext(t).evaluate(fingers)
