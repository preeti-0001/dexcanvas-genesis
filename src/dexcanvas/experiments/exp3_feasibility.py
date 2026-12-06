"""Experiment 3 - geometric vs physical feasibility of finger subsets.

For every trajectory and every subset of the fingers that touch the object:
  * the five geometric metrics and the geometry verdict,
  * a Genesis pick-and-drop (approach, close, lift, hold, transport, place, release) for every
    geometry-passing subset (within budget) AND for a random AUDIT sample of geometry-failing
    subsets, so false negatives of the geometry stage are measured instead of assumed away,
  * an all-fingers control run; if the control fails, that trajectory's physics is not trusted.

Reported: confusion matrix geometry-vs-physics (audited rows only), per-metric AUC for
predicting physical success, rank correlation of geometry score with contact stability, and
the minimum finger count under geometry-only vs geometry+physics.
Without a runner (no Genesis) only the geometry columns are produced.
"""

from __future__ import annotations

import numpy as np

from ..grasp.geometry_eval import GeoThresholds, GeometryContext
from ..grasp.importance import compute_importance
from ..grasp.physical import PhysicalParams
from ..interface import all_subsets
from ..model import FINGERS
from .common import Item, Out

METRICS = ("coverage", "opposition", "force_balance", "torque_balance", "persistence")


def evaluate_item(it: Item, thr: GeoThresholds, pp: PhysicalParams, audit_frac: float,
                  budget: int, rng: np.random.Generator) -> list[dict]:
    t = it.traj
    imp = compute_importance(t)
    ctx = GeometryContext(t)
    subsets = [s for s in all_subsets() if set(s) <= set(imp.fingers)]
    rows = []
    for s in subsets:
        m = ctx.evaluate(s)
        rows.append({"traj": t.trajectory_id, "object": it.group, "fingers": "+".join(s), "n": len(s),
                     **{k: getattr(m, k) for k in METRICS}, "geo_score": m.score,
                     "geo_pass": bool(m.passes(thr)), "physical": None, "phys_success": None,
                     "contact_stability": None, "slip_m": None, "slip_rad": None, "lift": None,
                     "dropped": None, "placed": None, "place_err_m": None, "audit": False,
                     "control_ok": None})
    if it.runner is None:
        return rows

    def run(r):
        s = tuple(r["fingers"].split("+"))
        res = it.runner(s, tuple(f for f in FINGERS if f not in s))
        r.update(physical=True, phys_success=bool(res.success(pp)), contact_stability=res.contact_stability,
                 slip_m=res.slip_m, slip_rad=res.slip_rad, lift=res.lift_success, dropped=res.drop_success,
                 placed=res.placed, place_err_m=res.place_error_m)

    ctrl = next((r for r in rows if r["n"] == len(imp.fingers)), None)
    if ctrl is not None:
        run(ctrl)
        ok = bool(ctrl["phys_success"])
        for r in rows:
            r["control_ok"] = ok
        if not ok:                                   # physics setup, not the grasp, is suspect
            return rows
    passing = sorted([r for r in rows if r["geo_pass"] and r["physical"] is None], key=lambda r: r["n"])
    for r in passing[:budget]:
        run(r)
    failing = [r for r in rows if not r["geo_pass"] and r["physical"] is None]
    k = int(round(audit_frac * len(failing)))
    for i in rng.permutation(len(failing))[:k]:
        failing[i]["audit"] = True
        run(failing[i])
    return rows


def _auc(y, x):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x)) if len(set(y)) == 2 else None


def summarise(rows: list[dict]) -> dict:
    res: dict = {"n_trajectories": len({r["traj"] for r in rows}), "n_subsets": len(rows)}
    phys = [r for r in rows if r["physical"] and r["control_ok"] is not False and r["phys_success"] is not None]
    res["n_physical_runs"] = len(phys)
    if not phys:
        res["note"] = "no physical runs (no Genesis runner, or every control run failed)"
        res["control_failed_trajectories"] = sorted({r["traj"] for r in rows if r["control_ok"] is False})
        return res
    tp = sum(r["geo_pass"] and r["phys_success"] for r in phys)
    fp = sum(r["geo_pass"] and not r["phys_success"] for r in phys)
    audited = [r for r in phys if not r["geo_pass"]]
    fn = sum(r["phys_success"] for r in audited)
    tn = len(audited) - fn
    res["confusion"] = {"geo_pass_phys_pass": tp, "geo_pass_phys_fail": fp,
                        "geo_fail_phys_pass(audit)": fn, "geo_fail_phys_fail(audit)": tn,
                        "precision_of_geometry": tp / (tp + fp) if tp + fp else None,
                        "audit_false_negative_rate": fn / len(audited) if audited else None,
                        "caution": "audit rows are a random sample of geometry failures; rates for the "
                                   "geometry-failing class apply to that sample only"}
    y = [int(r["phys_success"]) for r in phys]
    res["auc_of_metric_for_physical_success"] = {k: _auc(y, [r[k] for r in phys]) for k in (*METRICS, "geo_score")}
    from scipy.stats import spearmanr
    ok = [r for r in phys if r["contact_stability"] is not None]
    if len(ok) > 3 and np.ptp([r["geo_score"] for r in ok]) > 0 and np.ptp([r["contact_stability"] for r in ok]) > 0:
        res["spearman_geo_score_vs_contact_stability"] = float(spearmanr([r["geo_score"] for r in ok],
                                                                         [r["contact_stability"] for r in ok])[0])
    by_n = {}
    for n in range(1, 6):
        r = [x for x in phys if x["n"] == n]
        if r:
            by_n[n] = {"runs": len(r), "success": float(np.mean([x["phys_success"] for x in r])),
                       "lift": float(np.mean([x["lift"] for x in r])),
                       "dropped": float(np.mean([x["dropped"] for x in r])),
                       "placed": float(np.mean([x["placed"] for x in r])),
                       "contact_stability": float(np.mean([x["contact_stability"] for x in r])),
                       "slip_m": float(np.mean([x["slip_m"] for x in r]))}
    res["by_finger_count"] = by_n

    trajs = {}
    for r in rows:
        trajs.setdefault(r["traj"], []).append(r)
    geo_min, both_min, agree = [], [], 0
    for rr in trajs.values():
        if any(r["control_ok"] is False for r in rr):
            continue
        g = [r["n"] for r in rr if r["geo_pass"]]
        b = [r["n"] for r in rr if r["geo_pass"] and r["phys_success"]]
        if g:
            geo_min.append(min(g))
        if b:
            both_min.append(min(b))
    res["min_fingers"] = {"geometry_only_mean": float(np.mean(geo_min)) if geo_min else None,
                          "geometry_plus_physics_mean": float(np.mean(both_min)) if both_min else None,
                          "n_traj_geo": len(geo_min), "n_traj_both": len(both_min),
                          "no_subset_passes_both": len(trajs) - len(both_min)}
    return res


def run(items: list[Item], out: Out, thr: GeoThresholds | None = None, pp: PhysicalParams | None = None,
        audit_frac: float = 0.25, budget: int = 8, seed: int = 0) -> dict:
    thr, pp = thr or GeoThresholds(), pp or PhysicalParams()
    rng = np.random.default_rng(seed)
    rows, skipped = [], []
    for it in items:
        try:
            rows += evaluate_item(it, thr, pp, audit_frac, budget, rng)
        except ValueError as e:
            skipped.append({"traj": it.traj.trajectory_id, "reason": str(e)})
        out.csv("subsets.csv", rows)                           # incremental: survives an interrupted run
    res = summarise(rows)
    res["skipped"] = skipped
    out.json("summary.json", res)
    _plot(res, out)
    out.manifest({"seed": seed, "audit_frac": audit_frac, "budget": budget})
    return res


def _plot(res: dict, out: Out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bn = res.get("by_finger_count")
    if not bn:
        return
    ks = sorted(bn)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for key in ("success", "lift", "placed", "contact_stability"):
        ax.plot(ks, [bn[k][key] for k in ks], marker="o", label=key)
    ax.set_xlabel("fingers kept"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7); ax.set_title("Physical outcome by finger count")
    out.fig("by_finger_count.png", fig)
