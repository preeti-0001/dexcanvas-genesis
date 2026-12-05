from __future__ import annotations

import numpy as np
import pytest

from dexcanvas.grasp.geometry_eval import GeoThresholds, GeometryContext, generate_configs
from dexcanvas.grasp.importance import compute_importance
from dexcanvas.grasp.physical import (PHASES, PhysicalParams, PhysicalResult, build_plan,
                                      find_grasp_frame, project_targets, score_rollout)
from dexcanvas.grasp.select import select_minimum_fingers
from dexcanvas.grasp.urdf_edit import remove_fingers
from dexcanvas.loader import row_to_trajectory
from dexcanvas.model import HAND_DOF_NAMES
from conftest import make_row

# pinch pair: thumb (-x side) and index (+x side) opposed; middle sits right next to index and
# duplicates it; ring touches briefly and pushes sideways (unbalanced, redundant in time)
def _rec(joint, f, pt, n=3):
    return {"hand_id": 0, "object_id": 0, "joint_name": joint, "total_force_world_n": f,
            "points": [{"position_world_m": [pt[0], pt[1] + 0.002 * i, pt[2]], "normal_force_n": 1.0}
                       for i in range(n)]}


def multi_finger_traj(T=60):
    row = make_row(T=T, with_contacts=False)
    contacts = []
    for t in range(T):
        recs = []
        if t >= 10:
            recs += [_rec("thumb3", [2.0, 0, 0], [-0.03, 0.0, 0.0], n=5),
                     _rec("index4", [-2.0, 0, 0], [0.03, 0.0, 0.0], n=5)]
        if t >= 15:
            recs += [_rec("middle4", [-1.0, 0, 0], [0.03, 0.02, 0.0], n=3)]    # near index
        if 30 <= t < 40:
            recs += [_rec("ring4", [0.0, 1.0, 0], [0.0, 0.04, 0.02], n=1)]
        contacts.append(recs)
    row["contacts"] = contacts
    return row_to_trajectory(row)


def test_importance_ranks_redundant_fingers_first():
    imp = compute_importance(multi_finger_traj())
    assert set(imp.fingers) == {"thumb", "index", "middle", "ring"}
    order = imp.removal_order
    assert order[-1] in ("thumb", "index")              # the opposed pinch pair matters most
    assert imp.persist["thumb"] > imp.persist["ring"]
    assert imp.area["thumb"] == pytest.approx(1.0) and imp.area["ring"] < imp.area["middle"]
    assert imp.overlap["middle"] > imp.overlap["thumb"] - 1e-9 or imp.overlap["middle"] > 0
    assert imp.score["ring"] < imp.score["thumb"] and imp.score["middle"] < imp.score["index"]


def test_importance_requires_finger_contacts():
    row = make_row(T=10, with_contacts=False)
    with pytest.raises(ValueError, match="no finger contacts"):
        compute_importance(row_to_trajectory(row))


def test_geometry_opposed_pair_passes_single_finger_fails():
    t = multi_finger_traj()
    ctx = GeometryContext(t)
    thr = GeoThresholds()
    pair = ctx.evaluate(("thumb", "index"))
    assert pair.opposition > 0.99 and pair.force_balance > 0.99
    assert pair.persistence == pytest.approx(1.0)
    assert not ctx.evaluate(("index",)).passes(thr)
    assert ctx.evaluate(("index",)).opposition == 0.0
    # losing the thumb leaves only same-direction pushes: no opposition
    assert ctx.evaluate(("index", "middle")).opposition == 0.0
    # coverage counts retained points: thumb+index hold 10 of 10+... points per frame
    assert 0.4 < pair.coverage < 1.0
    all_f = ctx.evaluate(("thumb", "index", "middle", "ring"))
    assert all_f.coverage == pytest.approx(1.0)


def test_generate_configs_smallest_first_and_deterministic():
    imp = compute_importance(multi_finger_traj())
    cfgs = generate_configs(imp)
    sizes = [len(c) for c in cfgs]
    assert sizes == sorted(sizes) and len(cfgs) == 2**4 - 1
    best2 = [c for c in cfgs if len(c) == 2][0]
    assert set(best2) <= {"thumb", "index", "middle"}      # top-ranked pair tried first, never the ring


URDF = """<robot name="h">
<link name="palm"/><link name="thumb1"/><link name="thumb2"/><link name="index1"/><link name="index2"/>
<joint name="j1_thumb_cmc_abd" type="revolute"><parent link="palm"/><child link="thumb1"/></joint>
<joint name="j1_thumb_ip" type="revolute"><parent link="thumb1"/><child link="thumb2"/></joint>
<joint name="j2_index_mcp_abd" type="revolute"><parent link="palm"/><child link="index1"/></joint>
<joint name="j2_index_pip" type="revolute"><parent link="index1"/><child link="index2"/></joint>
</robot>"""


def test_urdf_edit_removes_chain_and_reports_remaining_dofs(tmp_path):
    src = tmp_path / "h.urdf"; src.write_text(URDF)
    out, dofs = remove_fingers(src, ["thumb"], tmp_path / "h_no_thumb.urdf")
    text = out.read_text()
    assert "thumb" not in text and "index1" in text
    assert "j1_thumb_ip" not in dofs and "j2_index_pip" in dofs and dofs[:6] == list(HAND_DOF_NAMES[:6])
    with pytest.raises(ValueError):
        remove_fingers(src, ["ring"], tmp_path / "x.urdf")


def test_plan_phases_and_projection():
    t = multi_finger_traj()
    assert find_grasp_frame(t) == 10
    p = PhysicalParams()
    plan = build_plan(t, p)
    assert plan.base_target.shape[1] == 28 and len(plan.phase) == len(plan.base_target)
    order = [PHASES[i] for i in dict.fromkeys(plan.phase.tolist())]
    assert order == list(PHASES)                                  # every phase, in order
    lift = plan.base_target[plan.steps("lift")]
    assert lift[-1, 2] - lift[0, 2] == pytest.approx(p.lift_m, abs=1e-6)
    tr = plan.base_target[plan.steps("transport")]
    assert tr[-1, 0] - tr[0, 0] == pytest.approx(p.transport_m, abs=1e-6)
    assert plan.target_pos[0] == pytest.approx(plan.object_init_pos[0] + p.transport_m)
    kept = [n for n in HAND_DOF_NAMES if "thumb" not in n]
    assert project_targets(plan, kept).shape == (len(plan.base_target), 28 - 6)


def _rollout(plan, p, carry_object=True, slip=0.0):
    """Synthetic rollout: object glued to the hand (optionally drifting) then released."""
    N = len(plan.phase)
    hand_pos = plan.base_target[:, :3].copy()
    obj = plan.object_init_pos + (hand_pos - plan.base_target[plan.steps("close")[-1], :3])
    if not carry_object:
        obj = np.tile(plan.object_init_pos, (N, 1))              # never lifted
    obj = obj.copy()
    obj[np.isin(plan.phase, [PHASES.index("lift"), PHASES.index("hold"), PHASES.index("transport")]), 0] += slip
    # after release the object rests at the hand's last position, on the table
    rel = plan.steps("release")[0]
    obj[rel:, 2] = plan.object_init_pos[2]
    return obj, np.zeros((N, 3)), hand_pos, np.zeros((N, 3)), np.full(N, 2)


def test_score_rollout_success_slip_and_no_lift():
    t = multi_finger_traj(); p = PhysicalParams(); plan = build_plan(t, p)
    ok = score_rollout(plan, p, ("thumb", "index"), *_rollout(plan, p))
    assert ok.lift_success and not ok.drop_success and ok.placed and ok.success(p)
    assert ok.slip_m < 1e-6 and ok.contact_stability == 1.0

    slipped = score_rollout(plan, p, ("thumb", "index"), *_rollout(plan, p, slip=0.04))
    assert slipped.slip_m >= 0.04 and not slipped.success(p)

    nolift = score_rollout(plan, p, ("thumb", "index"), *_rollout(plan, p, carry_object=False))
    assert not nolift.lift_success and not nolift.success(p)

    obj, orv, hp, hrv, touch = _rollout(plan, p)
    r = score_rollout(plan, p, ("thumb", "index"), obj, orv, hp, hrv, np.zeros_like(touch))
    assert r.contact_stability == 0.0 and not r.success(p)       # lifted but no recorded contact


def _fake_runner(good: set[frozenset]):
    calls = []

    def run(fingers, removed):
        calls.append(fingers)
        ok = frozenset(fingers) in good
        return PhysicalResult(fingers, 1.0 if ok else 0.1, 0.001 if ok else 0.05, 0.0,
                              ok, not ok, ok, 0.001 if ok else 0.2)
    run.calls = calls
    return run


def test_selection_picks_fewest_fingers_passing_both_stages():
    t = multi_finger_traj()
    good = {frozenset(s) for s in (("thumb", "index"), ("thumb", "index", "middle"),
                                   ("thumb", "index", "middle", "ring"))}
    runner = _fake_runner(good)
    sel = select_minimum_fingers(t, runner)
    assert set(sel.selected.fingers) == {"thumb", "index"}
    assert sel.control is not None and sel.control.physical_pass
    assert sel.skipped_geometry > 0                      # single fingers rejected without any physics run
    assert all(len(c) >= 2 for c in runner.calls[1:])    # geometry gate: no single-finger physics runs


def test_selection_continues_past_physical_failure_and_flags_bad_control():
    t = multi_finger_traj()
    # the pair passes geometry but fails physics; (thumb, index, middle) is rejected by geometry
    # (its offset middle contact breaks torque balance), so the next physical run is thumb+index+ring
    runner = _fake_runner({frozenset(("thumb", "index", "ring"))})
    sel = select_minimum_fingers(t, runner, run_control=False)
    assert set(sel.selected.fingers) == {"thumb", "index", "ring"}
    assert runner.calls[0] == ("thumb", "index") or set(runner.calls[0]) == {"thumb", "index"}
    assert frozenset(("thumb", "index", "middle")) not in [frozenset(c) for c in runner.calls]
    bad = select_minimum_fingers(t, _fake_runner(set()))
    assert bad.selected is None and any("CONTROL" in w for w in bad.warnings)


def test_geometry_only_mode_reports_smallest_geometric_pass():
    sel = select_minimum_fingers(multi_finger_traj(), None)
    assert sel.selected is None and sel.runs == 0 and any("geometry only" in w for w in sel.warnings)
