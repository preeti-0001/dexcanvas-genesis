"""Inference: new object geometry + task -> smallest predicted-feasible finger subset.

``base`` bundles need only the object's point cloud and the task. ``contact`` bundles also
need a demonstration (or grasp proposal) of that object, passed as ``trajectory``; without
one they cannot be used and this raises, instead of silently dropping the contact features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..grasp.geometry_eval import GeoThresholds, GeometryContext
from ..grasp.importance import compute_importance
from ..grasp.physical import PhysicalParams
from ..interface import FingerConfig, all_subsets
from ..model import Trajectory
from . import features as F
from .dataset import label_trajectory, needs_demo, trajectory_rows


def load_bundle(path: Path) -> dict:
    import joblib
    return joblib.load(path)


@dataclass
class Prediction:
    config: FingerConfig | None
    probability: float
    fallback: bool                      # True: nothing reached the threshold, argmax was used
    predicted_min_count: float | None
    table: list[tuple[tuple[str, ...], float]] = field(default_factory=list)  # all subsets
    notes: list[str] = field(default_factory=list)


def _subset_rows(bundle: dict, obj_points: np.ndarray, task: dict[str, float],
                 trajectory: Trajectory | None, pp: PhysicalParams, thr: GeoThresholds) -> list[dict]:
    if needs_demo(bundle["feature_set"]):
        if trajectory is None:
            raise ValueError("this model uses contact features: pass a demonstration trajectory, "
                             "or train/use a 'base' model for objects without one")
        imp = compute_importance(trajectory)
        recs = label_trajectory(trajectory, None, pp, thr, imp)        # geometry only, no physics
        return trajectory_rows(trajectory, recs, imp, obj_points, task)
    shared = {**F.object_features(obj_points), **task}
    return [{"fingers": "+".join(s), "features": {**shared, **F.subset_base_features(s)}}
            for s in all_subsets()]


def predict(bundle: dict, obj_points: np.ndarray, pp: PhysicalParams | None = None,
            action_label: str | None = None, trajectory: Trajectory | None = None,
            thr: GeoThresholds | None = None, threshold: float | None = None) -> Prediction:
    pp, thr = pp or PhysicalParams(), thr or GeoThresholds()
    threshold = bundle["threshold"] if threshold is None else threshold
    task = F.task_features(pp.lift_m, pp.transport_m, pp.friction, action_label, bundle["action_vocab"])
    rows = _subset_rows(bundle, obj_points, task, trajectory, pp, thr)

    X = np.array([[r["features"][c] for c in bundle["clf_cols"]] for r in rows], dtype=np.float64)
    clf = bundle["clf"]
    prob = clf.predict_proba(X)[:, list(clf.classes_).index(1)]

    table = [(tuple(r["fingers"].split("+")), float(p)) for r, p in zip(rows, prob)]
    order = sorted(range(len(table)), key=lambda i: (len(table[i][0]), -table[i][1]))
    feasible = [i for i in order if table[i][1] >= threshold]
    fallback = not feasible
    pick = feasible[0] if feasible else max(range(len(table)), key=lambda i: table[i][1])

    mc = None
    if bundle.get("reg") is not None:
        shared = rows[0]["features"]
        mc = float(bundle["reg"].predict(np.array([[shared[c] for c in bundle["reg_cols"]]]))[0])

    notes = []
    if fallback:
        notes.append(f"no subset reached probability {threshold}; returning the most likely one")
    if mc is not None and round(mc) != len(table[pick][0]):
        notes.append(f"min-count regressor says ~{mc:.1f} fingers, classifier selection uses "
                     f"{len(table[pick][0])}")
    return Prediction(FingerConfig(table[pick][0]), table[pick][1], fallback, mc, table, notes)


def format_prediction(p: Prediction, top: int = 8) -> str:
    L = [f"selected: {p.config}  (P(feasible) = {p.probability:.2f}"
         f"{', FALLBACK' if p.fallback else ''})"]
    if p.predicted_min_count is not None:
        L.append(f"predicted minimum finger count: {p.predicted_min_count:.2f}")
    L += [f"note: {n}" for n in p.notes]
    L.append("most likely feasible subsets:")
    for s, pr in sorted(p.table, key=lambda x: -x[1])[:top]:
        L.append(f"  {'+'.join(s):<28} {pr:.2f}")
    return "\n".join(L)
