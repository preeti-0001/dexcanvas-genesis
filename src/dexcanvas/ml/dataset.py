"""Generate labelled training data: for each trajectory, evaluate every finger subset.

Label rules (``source`` records where each label came from, so nothing is hidden):

  geometry   subset fails the geometric thresholds            -> infeasible (no physics needed)
  physical   subset passes geometry and ran in Genesis        -> feasible iff the pick-and-drop succeeded
  untested   passes geometry but the physics budget ran out   -> unlabelled (excluded from training,
                                                                 NOT assumed feasible or infeasible)
  control_failed  the all-fingers control run failed          -> no physical label is trusted for this
                                                                 trajectory, physics is skipped

The physical runner is injected (same signature as in grasp.select), so labelling logic is
testable without Genesis. ``min_count`` is the smallest feasible subset size, defined only
when every smaller subset has a known label (otherwise it is right-censored and excluded).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from itertools import combinations
from typing import Callable

import numpy as np

from ..grasp.geometry_eval import GeoThresholds, GeometricMetrics, GeometryContext
from ..grasp.importance import FingerImportance, compute_importance
from ..grasp.physical import PhysicalParams, PhysicalResult
from ..interface import all_subsets
from ..model import FINGERS, Trajectory
from . import features as F

Runner = Callable[[tuple[str, ...], tuple[str, ...]], PhysicalResult]


@dataclass
class SubsetRecord:
    fingers: tuple[str, ...]
    geometry: GeometricMetrics
    geometry_pass: bool
    physical: PhysicalResult | None = None
    feasible: int | None = None        # 1 / 0 / None (unlabelled)
    source: str = "untested"


SUBSET_MODES = ("existing", "all")


def candidate_subsets(imp: FingerImportance, mode: str = "all") -> list[tuple[str, ...]]:
    """Finger subsets to label for one trajectory.

    all       the 31 non-empty subsets of the five fingers
    existing  only subsets of the fingers that actually touch the object in this trajectory
              (2^k - 1 subsets for k touching fingers); fingers that never touch are always absent
    """
    if mode == "all":
        return all_subsets()
    if mode == "existing":
        base = [f for f in FINGERS if f in imp.fingers]
        return [c for k in range(1, len(base) + 1) for c in combinations(base, k)]
    raise ValueError(f"subset mode must be one of {SUBSET_MODES}, got {mode!r}")


def label_trajectory(t: Trajectory, runner: Runner | None, pp: PhysicalParams,
                     thr: GeoThresholds, imp: FingerImportance, physical_budget: int = 8,
                     subsets: list[tuple[str, ...]] | None = None) -> list[SubsetRecord]:
    ctx = GeometryContext(t)
    recs = {s: SubsetRecord(s, ctx.evaluate(s), False) for s in (subsets or all_subsets())}
    for r in recs.values():
        r.geometry_pass = r.geometry.passes(thr)
        if not r.geometry_pass:
            r.feasible, r.source = 0, "geometry"

    if runner is None:
        return list(recs.values())

    full = tuple(FINGERS)
    removed_of = lambda s: tuple(f for f in FINGERS if f not in s)  # noqa: E731

    # control first (always the unmodified five-finger hand, even when only a subset of the
    # fingers is being labelled): if it cannot do the task, physical labels mean nothing
    control = runner(full, ())
    ok = control.success(pp)
    if full in recs:
        recs[full].physical = control
    if not ok:
        for r in recs.values():
            if r.geometry_pass:
                r.source = "control_failed"
        return list(recs.values())
    if full in recs and recs[full].geometry_pass:
        recs[full].feasible, recs[full].source = 1, "physical"

    cands = [r for r in recs.values() if r.geometry_pass and r.source == "untested"]
    cands.sort(key=lambda r: (len(r.fingers), -sum(imp.score.get(f, 0.0) for f in r.fingers)))
    for r in cands[:physical_budget]:
        r.physical = runner(r.fingers, removed_of(r.fingers))
        r.feasible = int(r.physical.success(pp))
        r.source = "physical"
    return list(recs.values())


def min_count_label(records: list[SubsetRecord]) -> int | None:
    """Smallest feasible subset size, or None if censored / nothing feasible."""
    by_size: dict[int, list[SubsetRecord]] = {}
    for r in records:
        by_size.setdefault(len(r.fingers), []).append(r)
    for n in sorted(by_size):
        if any(r.feasible == 1 for r in by_size[n]):
            return n
        if any(r.feasible is None for r in by_size[n]):
            return None            # an untested subset of this size could have been feasible
    return None


def trajectory_rows(t: Trajectory, records: list[SubsetRecord], imp: FingerImportance,
                    obj_points: np.ndarray, task: dict[str, float]) -> list[dict]:
    """One row per subset; ``features`` holds every column of both feature sets."""
    shared = {**F.object_features(obj_points), **task, **F.contact_features(t, imp),
              **F.contact_location_features(t, obj_points)}
    shares = F.force_shares(t)
    mc = min_count_label(records)
    rows = []
    for r in records:
        feats = {**shared, **F.subset_base_features(r.fingers),
                 **F.subset_contact_features(r.fingers, imp, r.geometry, shares)}
        rows.append({"traj": t.trajectory_id, "group": t.object_category,
                     "fingers": "+".join(r.fingers), "features": feats,
                     "feasible": r.feasible, "source": r.source, "min_count": mc})
    return rows


def build_trajectory_dataset(t: Trajectory, runner: Runner | None, obj_points: np.ndarray,
                             pp: PhysicalParams, thr: GeoThresholds, action_vocab: list[str],
                             physical_budget: int = 8, subset_mode: str = "all",
                             skip: set[tuple[str, str]] | None = None) -> list[dict]:
    """Rows for one trajectory. ``subset_mode`` is ``"all"`` (31 subsets) or ``"existing"``
    (subsets of the touching fingers only). Rows whose (traj, fingers) key is in ``skip`` are
    not built; if every candidate is in ``skip`` nothing is labelled or simulated."""
    imp = compute_importance(t)           # raises ValueError for trajectories without finger contacts
    subsets = candidate_subsets(imp, subset_mode)
    if skip and all((t.trajectory_id, "+".join(s)) in skip for s in subsets):
        return []
    task = F.task_features(pp.lift_m, pp.transport_m, pp.friction, t.action_label, action_vocab)
    recs = label_trajectory(t, runner, pp, thr, imp, physical_budget, subsets)
    rows = trajectory_rows(t, recs, imp, obj_points, task)
    for r in rows:
        r["subset_mode"] = subset_mode
    if skip:
        rows = [r for r in rows if row_key(r) not in skip]
    return rows


# ---------------------------------------------------------------------------
# storage and matrices
# ---------------------------------------------------------------------------
def save_rows(rows: list[dict], path: Path, append: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def row_key(row: dict) -> tuple[str, str]:
    """Identity of a row: one trajectory, one finger subset."""
    return row["traj"], row["fingers"]


def existing_keys(path: Path) -> set[tuple[str, str]]:
    """Keys of the rows already stored in ``path`` (empty set if the file does not exist)."""
    if not Path(path).exists():
        return set()
    return {row_key(r) for r in load_rows(path)}


def rows_path(out: Path, subset_mode: str) -> Path:
    """Separate row file per subset mode: rows.jsonl -> rows_existing.jsonl / rows_all31.jsonl."""
    out = Path(out)
    tag = {"existing": "existing", "all": "all31"}[subset_mode]
    return out.with_name(f"{out.stem}_{tag}{out.suffix or '.jsonl'}")


def load_rows(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


# Column groups. 'base' is the deployable set; the others exist for ablations (experiment 2).
_SUBSET = ("s_has_", "s_n")
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "base": ("o_", "k_") + _SUBSET,
    "base_no_task": ("o_",) + _SUBSET,
    "base_no_object": ("k_",) + _SUBSET,
    "subset_only": _SUBSET,
    "contact": ("o_", "k_", "c_", "s_"),                       # everything
    "contact_only": ("c_", "s_"),                              # no object geometry / task
    "contact_no_loc": ("o_", "k_", "c_area", "c_unique", "c_persist", "c_overlap", "c_force",
                       "c_n_", "c_contact", "c_peak", "c_mean", "s_"),
}


def needs_demo(feature_set: str) -> bool:
    """True if the feature set uses contact data, i.e. needs a demonstration at inference."""
    return any(p in ("c_", "s_") or p.startswith("c_") for p in FEATURE_GROUPS[feature_set])


def feature_columns(rows: list[dict], feature_set: str) -> list[str]:
    if feature_set not in FEATURE_GROUPS:
        raise ValueError(f"feature_set must be one of {sorted(FEATURE_GROUPS)}")
    pre = FEATURE_GROUPS[feature_set]
    return [c for c in sorted(rows[0]["features"]) if c.startswith(pre)]


def subset_matrix(rows: list[dict], cols: list[str], labelled_only: bool = True):
    """X, y, groups, sources for the subset-feasibility classifier."""
    use = [r for r in rows if (r["feasible"] is not None or not labelled_only)]
    X = np.array([[r["features"][c] for c in cols] for r in use], dtype=np.float64)
    y = np.array([-1 if r["feasible"] is None else r["feasible"] for r in use], dtype=int)
    return X, y, np.array([r["group"] for r in use]), np.array([r["source"] for r in use]), use


TRAJ_LEVEL_PREFIX = ("o_", "k_", "c_")


def trajectory_matrix(rows: list[dict], feature_set: str):
    """One row per trajectory (subset columns dropped) for the minimum-count regressor."""
    seen: dict[str, dict] = {}
    for r in rows:
        if r["min_count"] is not None and r["traj"] not in seen:
            seen[r["traj"]] = r
    use = list(seen.values())
    cols = [c for c in feature_columns(rows, feature_set) if c.startswith(TRAJ_LEVEL_PREFIX)]
    X = np.array([[r["features"][c] for c in cols] for r in use], dtype=np.float64)
    y = np.array([r["min_count"] for r in use], dtype=float)
    return X, y, np.array([r["group"] for r in use]), cols, use
