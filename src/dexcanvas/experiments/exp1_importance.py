"""Experiment 1 - finger importance and redundancy across objects.

For every trajectory: contact area, spatial uniqueness, temporal persistence, temporal overlap
and force contribution per finger, two importance scores (the 4-criterion score with overlap,
and a variant with force contribution in place of overlap), and a validity check: does removing
the finger the score calls most redundant keep the grasp geometrically valid more often than
removing the finger it calls most important, or a random finger?

The validity check uses the geometric metrics only (cheap, no Genesis); experiment 3 repeats it
with physics.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..grasp.geometry_eval import GeoThresholds, GeometryContext
from ..grasp.importance import compute_importance
from ..ml.features import force_shares
from ..model import FINGERS
from .common import Item, Out, bootstrap_ci


def _spearman(a: list[float], b: list[float]) -> float:
    from scipy.stats import spearmanr
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def analyse(item: Item, thr: GeoThresholds, rng: np.random.Generator) -> tuple[list[dict], dict]:
    t = item.traj
    imp = compute_importance(t)
    share = force_shares(t)
    fmax = max(share[f] for f in imp.fingers) or 1.0
    rows = []
    for f in imp.fingers:
        force = share[f] / fmax
        score_force = float(np.mean([imp.area[f], imp.unique[f], imp.persist[f], force]))
        rows.append({"traj": t.trajectory_id, "object": item.group, "dataset": item.dataset, "finger": f,
                     "area": imp.area[f], "unique": imp.unique[f], "persist": imp.persist[f],
                     "overlap": imp.overlap[f], "force": share[f], "force_rel": force,
                     "score_overlap": imp.score[f], "score_force": score_force})

    # validity: remove ONE finger (lowest / highest importance / random) and test geometry
    ctx = GeometryContext(t)
    used = list(imp.fingers)
    order = imp.removal_order
    check = {"traj": t.trajectory_id, "object": item.group, "n_fingers": len(used)}
    if len(used) >= 3:                                            # need >= 2 left to say anything
        def ok(rem):
            kept = tuple(f for f in used if f != rem)
            return bool(ctx.evaluate(kept).passes(thr))
        rand = used[int(rng.integers(len(used)))]
        check.update(remove_lowest=ok(order[0]), remove_highest=ok(order[-1]), remove_random=ok(rand),
                     lowest=order[0], highest=order[-1])
    return rows, check


def run(items: list[Item], out: Out, thr: GeoThresholds | None = None, seed: int = 0) -> dict:
    thr = thr or GeoThresholds()
    rng = np.random.default_rng(seed)
    rows, checks, skipped = [], [], []
    for it in items:
        try:
            r, c = analyse(it, thr, rng)
        except ValueError as e:                                  # no finger contacts
            skipped.append({"traj": it.traj.trajectory_id, "reason": str(e)})
            continue
        rows += r
        checks.append(c)
    out.csv("importance_per_finger.csv", rows)
    out.csv("removal_validity.csv", checks)

    # per-object summary and within-object consistency of the removal order
    objs = sorted({r["object"] for r in rows})
    summary = []
    for o in objs:
        ro = [r for r in rows if r["object"] == o]
        trajs = sorted({r["traj"] for r in ro})
        s = {"object": o, "n_traj": len(trajs)}
        for f in FINGERS:
            v = [r["score_overlap"] for r in ro if r["finger"] == f]
            s[f"score_{f}"] = float(np.mean(v)) if v else None
            s[f"frac_most_redundant_{f}"] = float(np.mean([
                min((x for x in ro if x["traj"] == tj), key=lambda x: x["score_overlap"])["finger"] == f
                for tj in trajs]))
        rho = []                                                 # agreement between trajectories
        for a, b in combinations(trajs, 2):
            fa = {r["finger"]: r["score_overlap"] for r in ro if r["traj"] == a}
            fb = {r["finger"]: r["score_overlap"] for r in ro if r["traj"] == b}
            common = sorted(set(fa) & set(fb))
            rho.append(_spearman([fa[f] for f in common], [fb[f] for f in common]))
        rho = [x for x in rho if x == x]
        s["order_consistency_spearman"] = float(np.mean(rho)) if rho else None
        summary.append(s)
    out.csv("importance_per_object.csv", summary)

    # does the importance ranking predict removability?
    res = {"n_trajectories": len(checks), "skipped": skipped}
    valid = [c for c in checks if "remove_lowest" in c]
    for k in ("remove_lowest", "remove_highest", "remove_random"):
        v = [float(c[k]) for c in valid]
        m, lo, hi = bootstrap_ci(v)
        res[k] = {"geometry_pass_rate": m, "ci95": [lo, hi], "n": len(v)}
    res["score_variants_rank_agreement_spearman"] = _variant_agreement(rows)
    res["interpretation"] = ("If remove_lowest is not clearly above remove_highest and remove_random, "
                             "the importance score is not identifying redundant fingers on this data.")
    out.json("summary.json", res)
    _plots(rows, summary, res, out)
    out.manifest({"n_items": len(items)})
    return res


def _variant_agreement(rows: list[dict]) -> float | None:
    v = []
    for tj in {r["traj"] for r in rows}:
        rr = [r for r in rows if r["traj"] == tj]
        v.append(_spearman([r["score_overlap"] for r in rr], [r["score_force"] for r in rr]))
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else None


def _plots(rows, summary, res, out: Out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if summary:
        M = np.array([[np.nan if s[f"score_{f}"] is None else s[f"score_{f}"] for f in FINGERS] for s in summary])
        fig, ax = plt.subplots(figsize=(5, 0.35 * len(summary) + 1.5))
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(5), FINGERS); ax.set_yticks(range(len(summary)), [s["object"] for s in summary])
        fig.colorbar(im, label="importance (low = redundant)"); ax.set_title("Finger importance by object")
        out.fig("importance_heatmap.png", fig)
    ks = ("remove_lowest", "remove_highest", "remove_random")
    if all(res.get(k, {}).get("n") for k in ks):
        fig, ax = plt.subplots(figsize=(4, 3))
        m = [res[k]["geometry_pass_rate"] for k in ks]
        err = [[res[k]["geometry_pass_rate"] - res[k]["ci95"][0] for k in ks],
               [res[k]["ci95"][1] - res[k]["geometry_pass_rate"] for k in ks]]
        ax.bar(["lowest", "highest", "random"], m, yerr=np.nan_to_num(err), capsize=3)
        ax.set_ylabel("geometry still passes"); ax.set_ylim(0, 1); ax.set_title("Which finger is removed")
        out.fig("removal_validity.png", fig)
