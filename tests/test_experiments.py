"""Plumbing tests for the experiment suite on SYNTHETIC data. They prove that the code runs,
aggregates and writes correctly; they say nothing about how MinFinger performs on DexCanvas."""

from __future__ import annotations

import json

import numpy as np
import pytest

from test_ml import fake_runner, synth
from dexcanvas.experiments import common as EC
from dexcanvas.experiments import exp1_importance, exp2_ml, exp3_feasibility, exp4_policy, exp5_efficiency
from dexcanvas.experiments.external import finger_of_keypoint, sequence_to_trajectory
from dexcanvas.model import KEYPOINT_NAMES


def items(n=10, reps=2, with_runner=True):
    out = []
    for k in range(n):
        for rep in range(reps):
            t, pts, power = synth(k)
            t.trajectory_id = f"traj_{k * reps + rep + 1:08d}"
            out.append(EC.Item(t, pts, runner=fake_runner(power) if with_runner else None))
    return out


def test_exp1_writes_tables_and_validity(tmp_path):
    res = exp1_importance.run(items(6), EC.Out(tmp_path))
    assert (tmp_path / "importance_per_finger.csv").exists() and (tmp_path / "manifest.json").exists()
    assert res["n_trajectories"] == 12 and {"remove_lowest", "remove_highest", "remove_random"} <= set(res)


def test_exp2_protocols_ablations_and_holdout(tmp_path):
    pytest.importorskip("sklearn")
    res = exp2_ml.run(items(10), EC.Out(tmp_path), vocab=["pinch", "power"], ablations=["base", "subset_only", "contact"],
                      n_splits=5)
    assert res["n_objects"] == 10 and set(res["protocols"]) == {"rf/base", "rf/subset_only", "rf/contact"}
    assert "unseen_objects" in res["protocols"]["rf/base"] and res["holdout"]["test_objects"]
    assert res["holdout"]["base"]["feasibility_all_rows"]["n"] > 0
    assert (tmp_path / "ablation_table.csv").exists()
    # an informationless feature set must not look better than the real one
    a = res["protocols"]
    assert a["rf/subset_only"]["unseen_objects"]["feasibility_all_rows"]["auc"] <= \
        a["rf/base"]["unseen_objects"]["feasibility_all_rows"]["auc"] + 1e-9


def test_exp2_resumes_from_row_cache(tmp_path):
    pytest.importorskip("sklearn")
    its = items(4)
    exp2_ml.build_rows(its, exp2_ml.GeoThresholds(), exp2_ml.PhysicalParams(), ["pinch", "power"], 8, tmp_path / "c.jsonl")
    calls = []
    for it in its:
        r = it.runner
        it.runner = lambda f, rem, r=r: calls.append(1) or r(f, rem)
    rows = exp2_ml.build_rows(its, exp2_ml.GeoThresholds(), exp2_ml.PhysicalParams(), ["pinch", "power"], 8, tmp_path / "c.jsonl")
    assert not calls and len(rows) == 8 * 31


def test_exp3_confusion_and_audit(tmp_path):
    res = exp3_feasibility.run(items(6, 1), EC.Out(tmp_path), audit_frac=0.5, budget=8)
    cf = res["confusion"]
    assert cf["geo_pass_phys_pass"] > 0 and res["n_physical_runs"] > 0
    assert 1 in res["by_finger_count"] or 2 in res["by_finger_count"]
    assert res["min_fingers"]["geometry_plus_physics_mean"] >= res["min_fingers"]["geometry_only_mean"] - 1e-9


def test_exp3_without_runner_is_geometry_only(tmp_path):
    res = exp3_feasibility.run(items(2, 1, with_runner=False), EC.Out(tmp_path))
    assert res["n_physical_runs"] == 0 and "note" in res


# ---- experiment 4/5 aggregation with a FAKE arm runner (no torch, no learning is tested) -------------
def fake_arm(env, conf, cfg, seed):
    rng = np.random.default_rng(seed)
    full = len(conf) == 5
    ppo = [{"iter": i, "env_steps": (i + 1) * 1000, "success": min(1.0, 0.1 + 0.02 * i * (1.0 if full else 1.1)),
            "pose_err_m": 0.03 - 0.0002 * i, "rot_err_rad": 0.1, "contact_frac": 0.9, "effort_j": 5.0 if full else 2.0,
            "act_jerk": 3.0 if full else 2.0, "mean_reward": 1.0} for i in range(60)]
    fin = {"success": 0.9 + 0.01 * rng.normal(), "pose_err_m": 0.01, "rot_err_rad": 0.1, "contact_frac": 0.9,
           "effort_j": 5.0 if full else 2.0, "act_jerk": 3.0 if full else 2.0}
    return {"config": str(conf), "seed": seed, "active_dof": 28 if full else 16, "finger_dof": 22 if full else 8,
            "demo_keep_rate": 0.5, "n_demo_episodes": 8, "after_bc": {**fin, "success": 0.5}, "final": fin, "ppo": ppo,
            "train_seconds": 10.0, "bc_demo_sweep": {2: 0.2, 4: 0.4}, "env_steps_per_iter": 1000}


def test_exp4_exp5_aggregation(tmp_path):
    from dexcanvas.interface import FingerConfig
    arms = {"full": FingerConfig.parse("thumb+index+middle+ring+pinky"), "reduced": FingerConfig.parse("thumb+index")}
    cfg = exp4_policy.TrainCfg(seeds=(0, 1, 2, 3), demo_sweep=(2, 4))
    s4 = exp4_policy.run(lambda c: None, arms, EC.Out(tmp_path / "e4"), cfg, arm_runner=fake_arm, reference="full")
    v = s4["vs_reference"]["reduced"]
    assert v["success"]["n_pairs"] == 4 and v["effort_j"]["mean_diff"] == pytest.approx(-3.0)
    assert v["non_inferior_success"] is True
    assert s4["arms"]["reduced"]["steps_to_threshold"]["reached_in_seeds"] == 4
    s5 = exp5_efficiency.run(json.loads((tmp_path / "e4" / "summary.json").read_text()), EC.Out(tmp_path / "e5"))
    red = next(r for r in s5["table"] if r["arm"] == "reduced")
    assert red["finger_dof_vs_ref"] == pytest.approx(8 / 22) and "effort_j" in s5["verdict"][0]["reduced_cost_on"]


def test_non_inferiority_needs_enough_pairs():
    d = EC.paired_bootstrap([0.9], [0.9])
    assert EC.non_inferior(d, 0.1) is None                       # one pair: no interval, no claim
    d2 = EC.paired_bootstrap([0.9, 0.9, 0.9], [0.5, 0.5, 0.5])
    assert EC.non_inferior(d2, 0.1) is False


def test_split_by_object_never_shares_a_category():
    tr, te = EC.split_by_object(items(8, 2, False), 0.25, 0)
    assert not {i.group for i in tr} & {i.group for i in te} and te


# ---- external adapter ---------------------------------------------------------------------------------
def _seq(T=40):
    rng = np.random.default_rng(0)
    joints = np.zeros((T, 21, 3)) + [0.0, 0.0, 0.5]
    names = list(KEYPOINT_NAMES)
    g = np.linspace(-0.02, 0.02, 9)                    # dense cube surface samples (sparse corners would
    obj_pts = np.array([[x, y, z] for x in g for y in g for z in g   # never be within contact distance)
                        if max(abs(x), abs(y), abs(z)) > 0.0199])
    for t in range(T):                                   # thumb and index tips close in on the cube sides
        s = 0.02 + 0.05 * max(0, (15 - t)) / 15
        joints[t, names.index("thumb_tip")] = [-s - 0.003, 0, 0]
        joints[t, names.index("index_tip")] = [s + 0.003, 0, 0]
    return {"joints": joints, "joint_names": np.array(names), "obj_pos": np.zeros((T, 3)), "obj_rotvec": np.zeros((T, 3)),
            "fps": 30.0, "category": "cube", "sequence_id": "s1"}, obj_pts


def test_adapter_builds_proximity_contacts_that_feed_the_pipeline():
    from dexcanvas.grasp.importance import compute_importance
    z, pts = _seq()
    t = sequence_to_trajectory(z, pts, 0.012, "arctic")
    imp = compute_importance(t)
    assert set(imp.fingers) == {"thumb", "index"} and t.trajectory_id == "arctic_s1"
    assert finger_of_keypoint("index_tip") == "index" and finger_of_keypoint("palm") is None


def test_adapter_refuses_unlabelled_joints():
    z, pts = _seq()
    z["joint_names"] = np.array([f"j{i}" for i in range(21)])
    with pytest.raises(ValueError, match="identify fingers"):
        sequence_to_trajectory(z, pts)
