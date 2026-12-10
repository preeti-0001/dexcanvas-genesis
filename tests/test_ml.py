from __future__ import annotations

import numpy as np
import pytest

from conftest import make_row
from dexcanvas.grasp.geometry_eval import GeoThresholds
from dexcanvas.grasp.physical import PhysicalParams, PhysicalResult
from dexcanvas.interface import FingerConfig, all_subsets
from dexcanvas.loader import row_to_trajectory
from dexcanvas.ml import features as F
from dexcanvas.ml.dataset import (build_trajectory_dataset, existing_keys, feature_columns, load_rows,
                                  min_count_label, row_key, rows_path, save_rows, subset_matrix,
                                  trajectory_matrix, SubsetRecord)
from dexcanvas.model import FINGERS


# ---- synthetic world -------------------------------------------------------------------------
def box_points(extents, n=600, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.5, 0.5, (n, 3)) * np.asarray(extents)
    face = rng.integers(0, 3, n)                     # push samples onto the surface
    pts[np.arange(n), face] = np.sign(rng.uniform(-1, 1, n)) * np.asarray(extents)[face] / 2
    return pts


def _rec(joint, f, pt, n=3):
    return {"hand_id": 0, "object_id": 0, "joint_name": joint, "total_force_world_n": f,
            "points": [{"position_world_m": [pt[0], pt[1] + 0.002 * i, pt[2]], "normal_force_n": 1.0}
                       for i in range(n)]}


def synth(k: int, T=60):
    """Object k grows with k. Small -> thumb+index pinch, large -> add middle+ring (power grasp)."""
    size = 0.04 + 0.012 * k
    power = k >= 5
    row = make_row(T=T, with_contacts=False)
    row["trajectory_id"] = f"traj_{k + 1:08d}"
    row["objects"][0]["category"] = f"obj{k}"
    contacts = []
    for t in range(T):
        recs = []
        if t >= 10:
            h = size / 2
            recs += [_rec("thumb3", [3.0, 0, 0], [-h, 0, 0], 5), _rec("index4", [-1.5 if power else -3.0, 0, 0], [h, 0, 0], 5)]
            if power:
                recs += [_rec("middle4", [-1.0, 0, 0], [h, 0.0, 0.0], 3), _rec("ring4", [-0.5, 0, 0], [h, 0.0, 0.0], 2)]
        contacts.append(recs)
    row["contacts"] = contacts
    row["action_label"] = "power" if power else "pinch"
    return row_to_trajectory(row), box_points((size, size * 0.8, size * 1.2), seed=k), power


def fake_runner(power: bool):
    need = 3 if power else 2

    def run(fingers, removed):
        ok = "thumb" in fingers and "index" in fingers and len(fingers) >= need
        return PhysicalResult(fingers, 1.0 if ok else 0.1, 0.001 if ok else 0.05, 0.0, ok, not ok, ok, 0.001)
    return run


VOCAB = ["pinch", "power"]


@pytest.fixture(scope="module")
def rows():
    out = []
    for k in range(10):
        for rep in range(2):
            t, pts, power = synth(k)
            t.trajectory_id = f"traj_{k * 2 + rep + 1:08d}"
            out += build_trajectory_dataset(t, fake_runner(power), pts, PhysicalParams(), GeoThresholds(), VOCAB)
    return out


# ---- features ------------------------------------------------------------------------------
def test_object_features_distinguish_shapes():
    rng = np.random.default_rng(0)
    sph = rng.normal(size=(800, 3)); sph /= np.linalg.norm(sph, axis=1, keepdims=True); sph *= 0.03
    rod = box_points((0.02, 0.02, 0.2), 800)
    fs, fr = F.object_features(sph), F.object_features(rod)
    assert fs["o_sphericity"] > 0.9 and fr["o_sphericity"] < fs["o_sphericity"]
    assert fr["o_ratio31"] < 0.2 and fs["o_ratio31"] > 0.9
    assert fr["o_e1"] == pytest.approx(0.2, rel=0.1)
    assert sum(fs[f"o_rhist{i}"] for i in range(F.N_RADIAL_BINS)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        F.object_features(np.zeros((3, 3)))


def test_object_features_are_rotation_invariant():
    from scipy.spatial.transform import Rotation
    P = box_points((0.05, 0.08, 0.12), 800)
    a = F.object_features(P)
    b = F.object_features(Rotation.from_euler("xyz", [0.7, -0.4, 1.9]).apply(P))
    for k in ("o_e1", "o_e2", "o_e3", "o_hull_volume", "o_sphericity", "o_r_max"):
        assert a[k] == pytest.approx(b[k], rel=1e-6)


def test_base_columns_exclude_contacts_and_geometry_metrics(rows):
    base = feature_columns(rows, "base")
    assert all(F.is_base_column(c) for c in base)
    assert not any(c.startswith(("c_", "s_geo", "s_importance", "s_force")) for c in base)
    assert "s_has_thumb" in base and "o_e1" in base and "k_lift_m" in base
    assert set(base) < set(feature_columns(rows, "contact"))


def test_task_vocab_unknown_action_is_minus_one():
    assert F.task_features(0.1, 0.15, 1.0, "nope", VOCAB)["k_action_code"] == -1.0


# ---- labelling --------------------------------------------------------------------------------
def test_dataset_has_31_subsets_per_trajectory_and_expected_labels(rows):
    first = [r for r in rows if r["traj"] == rows[0]["traj"]]
    assert len(first) == 31 and {r["fingers"] for r in first} == {"+".join(s) for s in all_subsets()}
    lab = {r["fingers"]: (r["feasible"], r["source"]) for r in first}
    assert lab["thumb"] == (0, "geometry")                       # single finger never passes geometry
    assert lab["thumb+index"] == (1, "physical")
    assert lab["index+middle+ring+pinky"][0] == 0                # no thumb -> physics fails or geometry rejects
    assert all(r["min_count"] == 2 for r in first)


def test_power_object_needs_three_fingers(rows):
    big = [r for r in rows if r["group"] == "obj9"]
    assert big[0]["min_count"] == 3
    assert {r["fingers"] for r in big if r["feasible"] == 1 and r["fingers"].count("+") == 2}


def test_control_failure_blocks_physical_labels():
    t, pts, power = synth(3)
    bad = lambda f, r: PhysicalResult(f, 0.0, 0.1, 0.0, False, True, False, 1.0)  # noqa: E731
    out = build_trajectory_dataset(t, bad, pts, PhysicalParams(), GeoThresholds(), VOCAB)
    assert all(r["feasible"] is None for r in out if r["source"] == "control_failed")
    assert not any(r["source"] == "physical" for r in out) and all(r["min_count"] is None for r in out)


def test_budget_leaves_untested_unlabelled_and_min_count_censored():
    t, pts, power = synth(7)
    out = build_trajectory_dataset(t, fake_runner(True), pts, PhysicalParams(), GeoThresholds(), VOCAB,
                                   physical_budget=0)
    assert any(r["source"] == "untested" and r["feasible"] is None for r in out)
    assert all(r["min_count"] is None for r in out)             # censored, never guessed


def test_min_count_label_rules(rows):
    g = lambda ok: SubsetRecord(("thumb",), None, True, feasible=ok)  # noqa: E731
    r = lambda fs, ok: SubsetRecord(fs, None, True, feasible=ok)      # noqa: E731
    assert min_count_label([r(("thumb",), 0), r(("thumb", "index"), 1)]) == 2
    assert min_count_label([r(("thumb",), None), r(("thumb", "index"), 1)]) is None   # censored
    assert min_count_label([r(("thumb",), 0), r(("thumb", "index"), 0)]) is None       # nothing feasible


def test_jsonl_roundtrip(rows, tmp_path):
    p = tmp_path / "d.jsonl"
    save_rows(rows[:40], p, append=False)
    back = load_rows(p)
    assert back[0]["features"] == rows[0]["features"] and len(back) == 40


def test_subset_modes_existing_vs_all():
    t, pts, power = synth(2)                                   # pinch: only thumb + index touch
    calls = []
    run = fake_runner(power)
    spy = lambda f, r: (calls.append(f), run(f, r))[1]        # noqa: E731
    ex = build_trajectory_dataset(t, spy, pts, PhysicalParams(), GeoThresholds(), VOCAB, subset_mode="existing")
    assert {r["fingers"] for r in ex} == {"thumb", "index", "thumb+index"}
    assert calls[0] == tuple(FINGERS)                          # control is still the full hand
    assert all(r["subset_mode"] == "existing" for r in ex)
    al = build_trajectory_dataset(t, run, pts, PhysicalParams(), GeoThresholds(), VOCAB, subset_mode="all")
    assert len(al) == 31 and all(r["subset_mode"] == "all" for r in al)
    with pytest.raises(ValueError):
        build_trajectory_dataset(t, run, pts, PhysicalParams(), GeoThresholds(), VOCAB, subset_mode="some")


def test_rows_path_separates_modes(tmp_path):
    out = tmp_path / "rows.jsonl"
    assert rows_path(out, "all").name == "rows_all31.jsonl"
    assert rows_path(out, "existing").name == "rows_existing.jsonl"


def test_existing_rows_are_not_rebuilt(tmp_path):
    t, pts, power = synth(6)
    p = tmp_path / "rows_all31.jsonl"
    first = build_trajectory_dataset(t, fake_runner(power), pts, PhysicalParams(), GeoThresholds(), VOCAB)
    save_rows(first[:10], p)                                    # pretend a run stopped part-way
    done = existing_keys(p)
    rest = build_trajectory_dataset(t, fake_runner(power), pts, PhysicalParams(), GeoThresholds(), VOCAB,
                                    skip=done)
    assert len(rest) == 21 and not {row_key(r) for r in rest} & done
    save_rows(rest, p)
    calls = []
    again = build_trajectory_dataset(t, lambda f, r: calls.append(f), pts, PhysicalParams(), GeoThresholds(),
                                     VOCAB, skip=existing_keys(p))
    assert again == [] and calls == []                          # nothing rebuilt, no physics run
    assert len(load_rows(p)) == 31 and existing_keys(tmp_path / "missing.jsonl") == set()


# ---- training and inference (real scikit-learn) -----------------------------------------------
def test_grouped_cv_and_selection_on_unseen_objects(rows):
    pytest.importorskip("sklearn")
    from dexcanvas.ml.train import cross_validate

    rep = cross_validate(rows, "base", "rf", n_splits=5, seed=0)
    assert rep["n_objects"] == 10 and "error" not in rep
    acc = rep["feasibility_all_rows"]
    assert acc["accuracy"] >= acc["majority_baseline"]            # beats predicting the majority class
    assert rep["selection"]["picked_truly_feasible"] >= 0.7
    assert rep["min_count"]["mae"] <= rep["min_count"]["mae_median_baseline"] + 1e-9
    assert cross_validate(rows, "contact", "rf", n_splits=5)["selection"]["picked_truly_feasible"] >= 0.7


def test_cv_is_grouped_by_object():
    pytest.importorskip("sklearn")
    from dexcanvas.ml.train import _folds
    groups = np.array([f"o{i // 6}" for i in range(60)])
    for tr, te in _folds(groups, 5):
        assert not set(groups[tr]) & set(groups[te])


def test_cv_reports_error_with_too_few_objects():
    pytest.importorskip("sklearn")
    from dexcanvas.ml.train import cross_validate
    t, pts, power = synth(2)
    one = build_trajectory_dataset(t, fake_runner(power), pts, PhysicalParams(), GeoThresholds(), VOCAB)
    assert "error" in cross_validate(one, "base")


def test_fit_save_load_predict_for_new_object(rows, tmp_path):
    pytest.importorskip("sklearn")
    from dexcanvas.ml.infer import format_prediction, load_bundle, predict
    from dexcanvas.ml.train import fit_and_save

    fit_and_save(rows, tmp_path / "m.joblib", "base", "rf", VOCAB)
    bundle = load_bundle(tmp_path / "m.joblib")
    small = predict(bundle, box_points((0.045, 0.036, 0.054), seed=99), action_label="pinch")
    big = predict(bundle, box_points((0.15, 0.12, 0.18), seed=98), action_label="power")
    assert "thumb" in small.config.fingers and "index" in small.config.fingers
    assert len(small.config) <= len(big.config) <= 5
    assert len(small.table) == 31 and 0 <= small.probability <= 1
    assert "selected:" in format_prediction(small)


def test_contact_model_requires_a_demonstration(rows, tmp_path):
    pytest.importorskip("sklearn")
    from dexcanvas.ml.infer import load_bundle, predict
    from dexcanvas.ml.train import fit_and_save

    fit_and_save(rows, tmp_path / "c.joblib", "contact", "rf", VOCAB)
    bundle = load_bundle(tmp_path / "c.joblib")
    t, pts, power = synth(8)
    with pytest.raises(ValueError, match="demonstration"):
        predict(bundle, pts)
    out = predict(bundle, pts, action_label="power", trajectory=t)
    assert out.config is not None and len(out.table) == 31


def test_threshold_fallback_is_flagged(rows, tmp_path):
    pytest.importorskip("sklearn")
    from dexcanvas.ml.infer import load_bundle, predict
    from dexcanvas.ml.train import fit_and_save

    fit_and_save(rows, tmp_path / "m.joblib", "base", "rf", VOCAB)
    out = predict(load_bundle(tmp_path / "m.joblib"), box_points((0.05, 0.04, 0.06)), threshold=1.01)
    assert out.fallback and any("no subset reached" in n for n in out.notes)


def test_finger_config_interface():
    c = FingerConfig.parse("index+thumb")
    assert c.fingers == ("thumb", "index") and c.mask().tolist() == [1, 1, 0, 0, 0]
    assert c.removed == ("middle", "ring", "pinky") and len(all_subsets()) == 31
    with pytest.raises(ValueError):
        FingerConfig(("toe",))
