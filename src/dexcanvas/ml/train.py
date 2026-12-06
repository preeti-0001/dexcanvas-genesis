"""Train the subset-feasibility classifier and the minimum-finger-count regressor.

Validation is grouped by OBJECT CATEGORY: every fold's test objects are unseen in training.
A random row split would leak (the same object appears in train and test) and report
accuracy the model will not have on a genuinely new object.

Besides classifier metrics, ``selection_eval`` measures what actually matters: running the
inference rule (smallest predicted-feasible subset) on held-out trajectories.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import feature_columns, subset_matrix, trajectory_matrix


def _clf(backend: str, seed: int):
    if backend == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                      n_jobs=-1, random_state=seed)
    if backend == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.9,
                             eval_metric="logloss", random_state=seed, n_jobs=-1)
    raise ValueError(backend)


def _reg(backend: str, seed: int):
    if backend == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    if backend == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                            random_state=seed, n_jobs=-1)
    raise ValueError(backend)


def _folds(groups: np.ndarray, n_splits: int):
    from sklearn.model_selection import GroupKFold
    k = min(n_splits, len(set(groups)))
    if k < 2:
        return None
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def _cls_metrics(y, p, thr: float = 0.5) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    if len(y) == 0:
        return {"n": 0}
    pred = (p >= thr).astype(int)
    m = {"n": int(len(y)), "positive_rate": float(np.mean(y)),
         "accuracy": float(accuracy_score(y, pred)),
         "majority_baseline": float(max(np.mean(y), 1 - np.mean(y))),
         "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
         "f1": float(f1_score(y, pred, zero_division=0))}
    m["auc"] = float(roc_auc_score(y, p)) if len(set(y)) == 2 else None
    return m


def selection_eval(use_rows: list[dict], prob: np.ndarray, thr: float = 0.5) -> dict:
    """Apply 'smallest predicted-feasible subset' per trajectory and compare with the labels."""
    by_traj: dict[str, list[int]] = {}
    for i, r in enumerate(use_rows):
        by_traj.setdefault(r["traj"], []).append(i)
    picked_ok, extra, n_known, n_fallback = [], [], 0, 0
    for idx in by_traj.values():
        order = sorted(idx, key=lambda i: (use_rows[i]["fingers"].count("+"), -prob[i]))
        ok = [i for i in order if prob[i] >= thr]
        if not ok:
            n_fallback += 1
        pick = ok[0] if ok else max(idx, key=lambda i: prob[i])
        lab = use_rows[pick]["feasible"]
        if lab is not None:
            n_known += 1
            picked_ok.append(lab)
        mc = use_rows[pick]["min_count"]
        if mc is not None:
            extra.append(use_rows[pick]["fingers"].count("+") + 1 - mc)
    return {"trajectories": len(by_traj), "picks_with_label": n_known,
            "picked_truly_feasible": float(np.mean(picked_ok)) if picked_ok else None,
            "mean_extra_fingers_vs_true_min": float(np.mean(extra)) if extra else None,
            "no_subset_predicted_feasible": n_fallback}


def cross_validate(rows: list[dict], feature_set: str, backend: str = "rf", n_splits: int = 5,
                   seed: int = 0, thr: float = 0.5) -> dict:
    cols = feature_columns(rows, feature_set)
    X, y, groups, sources, use = subset_matrix(rows, cols)
    out: dict = {"feature_set": feature_set, "backend": backend, "n_rows": int(len(y)),
                 "n_objects": int(len(set(groups)))}
    folds = _folds(groups, n_splits)
    if folds is None or len(set(y)) < 2:
        out["error"] = "need >= 2 object categories and both labels present for cross-validation"
        return out

    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        if len(set(y[tr])) < 2:
            oof[te] = float(y[tr][0])
            continue
        m = _clf(backend, seed).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, list(m.classes_).index(1)]
    out["feasibility_all_rows"] = _cls_metrics(y, oof, thr)
    phys = sources == "physical"
    out["feasibility_physical_rows"] = _cls_metrics(y[phys], oof[phys], thr)
    out["selection"] = selection_eval(use, oof, thr)

    Xt, yt, gt, _, _ = trajectory_matrix(rows, feature_set)
    tf = _folds(gt, n_splits) if len(yt) else None
    if Xt.shape[1] == 0:
        out["min_count"] = {"n": int(len(yt)), "note": "feature set has no per-trajectory columns; "
                            "only the subset indicator is available, so no regressor is fitted"}
    elif tf is None or len(yt) < 4:
        out["min_count"] = {"error": "too few uncensored trajectories / objects for min-count CV"}
    else:
        pred = np.zeros(len(yt))
        for tr, te in tf:
            pred[te] = _reg(backend, seed).fit(Xt[tr], yt[tr]).predict(Xt[te])
        base = np.array([np.median(yt[tr]) for tr, te in tf for _ in te])
        out["min_count"] = {"n": int(len(yt)), "mae": float(np.mean(np.abs(pred - yt))),
                            "mae_median_baseline": float(np.mean(np.abs(base - yt))),
                            "exact_after_rounding": float(np.mean(np.clip(np.rint(pred), 1, 5) == yt))}
    return out


def fit_and_save(rows: list[dict], path: Path, feature_set: str, backend: str, action_vocab: list[str],
                 seed: int = 0, thr: float = 0.5, metrics: dict | None = None) -> dict:
    import joblib

    cols = feature_columns(rows, feature_set)
    X, y, _, _, _ = subset_matrix(rows, cols)
    if len(set(y)) < 2:
        raise ValueError("training labels contain a single class; generate more varied data")
    clf = _clf(backend, seed).fit(X, y)

    Xt, yt, _, tcols, _ = trajectory_matrix(rows, feature_set)
    reg = _reg(backend, seed).fit(Xt, yt) if len(yt) >= 2 else None

    bundle = {"clf": clf, "reg": reg, "clf_cols": cols, "reg_cols": tcols, "feature_set": feature_set,
              "backend": backend, "action_vocab": action_vocab, "threshold": thr,
              "metrics": metrics or {}, "n_train_rows": int(len(y))}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def evaluate_bundle(bundle: dict, rows: list[dict], thr: float | None = None) -> dict:
    """Score a trained bundle on rows it has never seen (new objects / another dataset).

    Rows must carry every column the bundle was trained on; use the same feature builder."""
    thr = bundle["threshold"] if thr is None else thr
    cols = bundle["clf_cols"]
    missing = [c for c in cols if c not in rows[0]["features"]]
    if missing:
        return {"error": f"rows lack {len(missing)} trained columns, e.g. {missing[:3]}"}
    use = [r for r in rows if r["feasible"] is not None]
    if not use:
        return {"error": "no labelled rows"}
    X = np.array([[r["features"][c] for c in cols] for r in use], dtype=np.float64)
    clf = bundle["clf"]
    p = clf.predict_proba(X)[:, list(clf.classes_).index(1)]
    y = np.array([r["feasible"] for r in use], dtype=int)
    src = np.array([r["source"] for r in use])
    out = {"n_rows": len(y), "n_objects": len({r["group"] for r in use}),
           "feasibility_all_rows": _cls_metrics(y, p, thr),
           "feasibility_physical_rows": _cls_metrics(y[src == "physical"], p[src == "physical"], thr),
           "selection": selection_eval(use, p, thr)}
    return out
