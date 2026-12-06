from __future__ import annotations

import numpy as np
import pytest

from test_ml import synth
from dexcanvas.grasp.physical import PhysicalParams, build_plan
from dexcanvas.interface import FingerConfig
from dexcanvas.policy import spec as S


@pytest.fixture(scope="module")
def ep():
    t, _, _ = synth(3)
    pp = PhysicalParams()
    plan = build_plan(t, pp)
    return plan, S.make_episode(plan), pp


def test_layout_dims():
    assert S.N_DOF == 28 and S.OBS_DIM == 78
    assert (S.DOF_FINGER[:6] == -1).all() and set(S.DOF_FINGER[6:]) == {0, 1, 2, 3, 4}


def test_masks_and_padding():
    c = FingerConfig.parse("thumb+index")
    kept = S.kept_idx(c)
    assert len(kept) == 6 + int(np.isin(S.DOF_FINGER, [0, 1]).sum()) and 6 < len(kept) < 28
    m = S.act_mask_from_finger_mask(c.mask())
    assert m[:6].all() and m.sum() == len(kept)
    q = np.ones((2, len(kept)))
    padded = S.pad(q, kept)
    assert padded.sum() == 2 * len(kept) and padded[:, np.setdiff1d(np.arange(28), kept)].sum() == 0


def test_obs_layout_contains_mask():
    c = FingerConfig.parse("thumb+index+ring")
    z = np.zeros((4, 28)); o = S.build_obs(z, z, np.zeros((4, 3)), np.tile([1., 0, 0, 0], (4, 1)),
                                           np.zeros((4, 3)), c.mask(), np.zeros(4), np.zeros(6))
    assert o.shape == (4, S.OBS_DIM) and np.allclose(o[:, S.MASK_SLICE], c.mask())


def test_expert_reproduces_plan_and_zeros_removed(ep):
    plan, e, _ = ep
    c = FingerConfig.parse("thumb+index")
    act, clip = S.expert_actions(e, c)
    assert act.shape == (e.horizon, 28) and clip < 0.02 and np.abs(act).max() <= 1
    removed = S.act_mask_from_finger_mask(c.mask()) == 0
    assert not act[:, removed].any()
    kept = S.kept_idx(c)
    q = e.q0.copy(); rec = []
    for a in act:
        q = q + a * S.SCALE; rec.append(q.copy())
    assert np.abs(np.array(rec)[:, kept] - e.targets[1:, kept]).max() < 1e-3


def test_reference_path_ends_at_target(ep):
    plan, e, _ = ep
    assert np.allclose(e.ref_obj[0], plan.object_init_pos)
    assert np.linalg.norm(e.ref_obj[-1][:2] - plan.target_pos[:2]) < 0.02


def test_reward_and_success(ep):
    plan, e, pp = ep
    ref = np.zeros((2, 3)); pos = np.array([[0, 0, 0], [0.2, 0, 0]])
    r, lost = S.step_reward(pos, ref, np.array([2, 2]), 2)
    assert r[0] > r[1] and not lost[0] and lost[1]
    z0 = plan.object_init_pos[2]
    final = np.tile(plan.target_pos, (2, 1)); final[1, 0] += 0.2
    ok = S.episode_success(np.full(2, z0 + pp.lift_m), final, np.zeros(2, bool), np.ones(2), plan, pp)
    assert ok.tolist() == [True, False]
    dropped = S.episode_success(np.full(2, z0 + pp.lift_m), np.tile(plan.target_pos, (2, 1)),
                                np.array([True, False]), np.ones(2), plan, pp)
    assert dropped.tolist() == [False, True]


def test_gae_matches_discounted_return_when_lambda_one():
    r = np.array([[1.0], [1.0], [1.0]]); v = np.zeros((3, 1))
    adv, ret = S.gae(r, v, np.zeros(1), gamma=0.5, lam=1.0)
    assert ret[:, 0] == pytest.approx([1.75, 1.5, 1.0])


def test_policy_does_not_import_ml():
    import pathlib
    for f in pathlib.Path(S.__file__).parent.glob("*.py"):
        assert "dexcanvas.ml" not in f.read_text().replace("``dexcanvas.ml``", "") and "from ..ml" not in f.read_text(), f


def test_torch_actor_masks_removed_dofs(ep):
    torch = pytest.importorskip("torch")
    from dexcanvas.policy import learn
    c = FingerConfig.parse("thumb+index")
    m = learn.make_actor_critic()
    o = torch.randn(5, S.OBS_DIM); o[:, S.MASK_SLICE] = torch.as_tensor(c.mask())
    mean = m.mean(o)
    removed = torch.as_tensor(S.act_mask_from_finger_mask(c.mask()) == 0)
    assert (mean[:, removed] == 0).all()
