"""Experiment 2 - ML minimum-finger prediction and generalisation.

Protocols (all report AUC / balanced accuracy, not just accuracy, because most subsets are
infeasible):
  seen_objects     GroupKFold by TRAJECTORY: other demonstrations of the same object are in
                   training. Optimistic reference; the gap to the next row measures leakage.
  unseen_objects   GroupKFold by OBJECT CATEGORY (the protocol to quote).
  holdout          fixed split by object category, model saved, scored with ``evaluate_bundle``.
  external:<name>  the DexCanvas-trained model scored on another dataset's rows (built with the
                   same feature code from adapter output; see ``external.py`` for caveats).
Feature ablations show which input groups carry the signal. Baselines: always thumb+index
(a pinch) and always all five fingers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..grasp.geometry_eval import GeoThresholds
from ..grasp.physical import PhysicalParams
from ..ml import dataset as D
from ..ml import train as T
from .common import Item, Out, split_by_object

ABLATIONS = ["base", "base_no_task", "base_no_object", "subset_only", "contact", "contact_only", "contact_no_loc"]


def build_rows(items: list[Item], thr: GeoThresholds, pp: PhysicalParams, vocab: list[str],
               budget: int, cache: Path | None = None) -> list[dict]:
    """Label every subset of every item (JSONL cache so an interrupted run resumes)."""
    done: dict[str, list[dict]] = {}
    if cache and cache.exists():
        for r in D.load_rows(cache):
            done.setdefault(r["traj"], []).append(r)
    rows: list[dict] = []
    for it in items:
        tid = it.traj.trajectory_id
        if tid in done:
            rows += done[tid]
            continue
        try:
            new = D.build_trajectory_dataset(it.traj, it.runner, it.points, pp, thr, vocab, budget)
        except ValueError:
            continue                                            # no finger contacts
        for r in new:
            r["dataset"] = it.dataset
        if cache:
            D.save_rows(new, cache)
        rows += new
    return rows


def _lookup_baselines(rows: list[dict], thr: float = 0.5) -> dict:
    out = {}
    by_traj: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_traj.setdefault(r["traj"], {})[r["fingers"]] = r
    for name, sub in (("always_thumb_index", "thumb+index"), ("always_all_five", "thumb+index+middle+ring+pinky")):
        ok, extra = [], []
        for subsets in by_traj.values():
            r = subsets.get(sub)
            if r is None or r["feasible"] is None:
                continue
            ok.append(r["feasible"])
            mc = r["min_count"]
            if mc is not None:
                extra.append(sub.count("+") + 1 - mc)
        out[name] = {"feasible_rate": float(np.mean(ok)) if ok else None, "n": len(ok),
                     "mean_extra_fingers_vs_true_min": float(np.mean(extra)) if extra else None}
    return out


def _regroup(rows: list[dict], key: str) -> list[dict]:
    return [{**r, "group": r[key]} for r in rows]


def run(items: list[Item], out: Out, external: dict[str, list[Item]] | None = None,
        thr: GeoThresholds | None = None, pp: PhysicalParams | None = None, vocab: list[str] | None = None,
        budget: int = 8, backends: tuple[str, ...] = ("rf",), ablations: list[str] | None = None,
        test_frac: float = 0.25, n_splits: int = 5, seed: int = 0) -> dict:
    thr, pp, vocab = thr or GeoThresholds(), pp or PhysicalParams(), vocab or []
    rows = build_rows(items, thr, pp, vocab, budget, out.dir / "rows_dexcanvas.jsonl")
    res: dict = {"n_rows": len(rows), "n_trajectories": len({r["traj"] for r in rows}),
                 "n_objects": len({r["group"] for r in rows}),
                 "label_sources": {s: sum(r["source"] == s for r in rows) for s in
                                   ("geometry", "physical", "untested", "control_failed")},
                 "protocols": {}}
    if not rows:
        res["error"] = "no labelled rows"
        out.json("summary.json", res)
        return res

    # --- cross-validation protocols and ablations --------------------------------------------
    for be in backends:
        for fs in (ablations or ABLATIONS):
            try:
                seen = T.cross_validate(_regroup(rows, "traj"), fs, be, n_splits, seed)
                unseen = T.cross_validate(rows, fs, be, n_splits, seed)
            except ValueError as e:
                seen = unseen = {"error": str(e)}
            res["protocols"][f"{be}/{fs}"] = {"seen_objects": seen, "unseen_objects": unseen}

    # --- fixed hold-out of whole object categories + saved model -------------------------------
    train_items, test_items = split_by_object(items, test_frac, seed)
    test_ids = {i.traj.trajectory_id for i in test_items}
    tr_rows = [r for r in rows if r["traj"] not in test_ids]
    te_rows = [r for r in rows if r["traj"] in test_ids]
    res["holdout"] = {"train_objects": sorted({i.group for i in train_items}),
                      "test_objects": sorted({i.group for i in test_items})}
    bundles = {}
    for fs in ("base", "contact"):
        try:
            b = T.fit_and_save(tr_rows, out.dir / f"model_{fs}.joblib", fs, backends[0], vocab, seed=seed)
            bundles[fs] = b
            res["holdout"][fs] = T.evaluate_bundle(b, te_rows)
        except ValueError as e:
            res["holdout"][fs] = {"error": str(e)}
    res["holdout"]["baselines"] = _lookup_baselines(te_rows)

    # --- external datasets ---------------------------------------------------------------------
    res["external"] = {}
    for name, ext_items in (external or {}).items():
        ext_rows = build_rows(ext_items, thr, pp, vocab, 0, out.dir / f"rows_{name}.jsonl")
        entry = {"n_rows": len(ext_rows), "n_objects": len({r["group"] for r in ext_rows}),
                 "label_note": "geometry-only labels (no rigid pick-and-drop is possible on this data)",
                 "baselines": _lookup_baselines(ext_rows)}
        if ext_rows:
            for fs in ("base", "contact"):
                try:
                    full = T.fit_and_save(rows, out.dir / f"model_all_{fs}.joblib", fs, backends[0], vocab, seed=seed)
                    entry[fs] = T.evaluate_bundle(full, ext_rows)
                except ValueError as e:
                    entry[fs] = {"error": str(e)}
        res["external"][name] = entry

    out.json("summary.json", res)
    out.csv("ablation_table.csv", _ablation_rows(res))
    _plot(res, out)
    out.manifest({"seed": seed, "backends": list(backends)})
    return res


def _g(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _ablation_rows(res: dict) -> list[dict]:
    rows = []
    for key, v in res["protocols"].items():
        for proto in ("seen_objects", "unseen_objects"):
            m = v[proto]
            rows.append({"model/features": key, "protocol": proto,
                         "auc": _g(m, "feasibility_all_rows", "auc"),
                         "balanced_acc": _g(m, "feasibility_all_rows", "balanced_accuracy"),
                         "auc_physical_rows": _g(m, "feasibility_physical_rows", "auc"),
                         "picked_truly_feasible": _g(m, "selection", "picked_truly_feasible"),
                         "extra_fingers_vs_min": _g(m, "selection", "mean_extra_fingers_vs_true_min"),
                         "min_count_mae": _g(m, "min_count", "mae"),
                         "min_count_mae_baseline": _g(m, "min_count", "mae_median_baseline"),
                         "error": m.get("error")})
    return rows


def _plot(res: dict, out: Out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(res["protocols"])
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.38
    for j, proto in enumerate(("seen_objects", "unseen_objects")):
        v = [_g(res["protocols"][k][proto], "feasibility_all_rows", "auc") or 0 for k in keys]
        ax.bar(np.arange(len(keys)) + (j - 0.5) * w, v, w, label=proto)
    ax.set_xticks(range(len(keys)), keys, rotation=40, ha="right"); ax.set_ylabel("AUC"); ax.legend()
    ax.set_ylim(0.4, 1.0); ax.set_title("Feasibility prediction: feature ablation x protocol")
    out.fig("ablation_auc.png", fig)
