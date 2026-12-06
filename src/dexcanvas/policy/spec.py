"""Numpy-only definition of the policy interface: observation layout, action masking, expert
actions, reward and success. Kept separate from torch and Genesis so it is unit-tested offline.

Fixed shapes for every finger configuration: observations and actions always use the full
28-DoF layout, zero-padded where fingers are removed, and the 5-bit finger mask is part of
the observation. One network can therefore serve every configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..grasp.physical import PHASES, PhysicalParams, Plan
from ..interface import FingerConfig
from ..model import FINGERS, HAND_DOF_NAMES

N_DOF = len(HAND_DOF_NAMES)                                   # 28
DOF_FINGER = np.array([-1] * 6 + [FINGERS.index(n.split("_")[1]) for n in HAND_DOF_NAMES[6:]])
DESC_KEYS = ("o_e1", "o_e2", "o_e3", "o_ratio21", "o_ratio31", "o_sphericity")

# per-policy-step action scale: [-1, 1] -> metres / radians of target change
SCALE = np.array([0.015] * 3 + [0.05] * 3 + [0.25] * (N_DOF - 6))

OBS_DIM = N_DOF + N_DOF + 3 + 4 + 3 + len(FINGERS) + 1 + len(DESC_KEYS)    # 78
MASK_SLICE = slice(N_DOF + N_DOF + 10, N_DOF + N_DOF + 10 + len(FINGERS))


def kept_idx(config: FingerConfig) -> np.ndarray:
    m = config.mask()
    return np.array([i for i in range(N_DOF) if DOF_FINGER[i] < 0 or m[DOF_FINGER[i]] > 0])


def act_mask_from_finger_mask(mask5: np.ndarray) -> np.ndarray:
    """[..., 5] finger mask -> [..., 28] mask of DoFs that exist (base DoFs always do)."""
    mask5 = np.asarray(mask5)
    out = np.ones(mask5.shape[:-1] + (N_DOF,), dtype=np.float32)
    for i, f in enumerate(DOF_FINGER):
        if f >= 0:
            out[..., i] = mask5[..., f]
    return out


def pad(q_kept: np.ndarray, kept: np.ndarray) -> np.ndarray:
    out = np.zeros(q_kept.shape[:-1] + (N_DOF,), dtype=np.float32)
    out[..., kept] = q_kept
    return out


def descriptor(obj_feats: dict[str, float]) -> np.ndarray:
    return np.array([obj_feats[k] for k in DESC_KEYS], dtype=np.float32)


def build_obs(q: np.ndarray, target: np.ndarray, obj_pos: np.ndarray, obj_quat: np.ndarray,
              ref_obj_pos: np.ndarray, mask5: np.ndarray, t_frac: np.ndarray,
              desc: np.ndarray) -> np.ndarray:
    """All arguments batched on axis 0. q/target are already padded to 28."""
    N = len(q)
    return np.concatenate([
        q, target, obj_pos - q[:, :3], obj_quat, ref_obj_pos - obj_pos,
        np.broadcast_to(mask5, (N, len(FINGERS))), np.reshape(t_frac, (N, 1)),
        np.broadcast_to(desc, (N, len(DESC_KEYS))),
    ], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# expert (scripted plan) -> demonstration actions
# ---------------------------------------------------------------------------
@dataclass
class Episode:
    start_step: int                # first plan step used (start of 'close')
    stride: int                    # sim steps per policy step
    horizon: int                   # policy steps per episode
    q0: np.ndarray                 # [28] starting target, full layout
    targets: np.ndarray            # [H+1, 28] expert target after each policy step
    ref_obj: np.ndarray            # [H+1, 3] reference object path


def make_episode(plan: Plan, stride: int = 10) -> Episode:
    s0 = int(plan.steps("close")[0])
    idx = np.arange(s0, len(plan.phase), stride)
    targets = plan.base_target[idx]
    horizon = len(targets) - 1
    # object-centric reference: the object should move with the wrist while it is carried
    ref = plan.object_init_pos[None, :] + (targets[:, :3] - targets[0, :3])
    ref[idx >= plan.steps("release")[0]] = ref[idx < plan.steps("release")[0]][-1]  # stays where placed
    return Episode(s0, stride, horizon, targets[0].copy(), targets, ref)


def expert_actions(ep: Episode, config: FingerConfig) -> tuple[np.ndarray, float]:
    """Actions in [-1,1]^28 (removed DoFs = 0) that reproduce the scripted targets, and the
    fraction of entries that had to be clipped (>0 means SCALE is too small for the plan)."""
    raw = np.diff(ep.targets, axis=0) / SCALE
    kept = kept_idx(config)
    clipped = float(np.mean(np.abs(raw[:, kept]) > 1.0 + 1e-9))   # only DoFs that exist count
    act = np.clip(raw, -1.0, 1.0)
    act *= act_mask_from_finger_mask(config.mask())
    return act.astype(np.float32), clipped


# ---------------------------------------------------------------------------
# reward and success
# ---------------------------------------------------------------------------
def step_reward(obj_pos: np.ndarray, ref_pos: np.ndarray, n_touch: np.ndarray, need: int,
                lost_dist: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Dense object-path tracking + contact bonus. Returns (reward [N], lost [N] bool)."""
    d = np.linalg.norm(obj_pos - ref_pos, axis=1)
    lost = d > lost_dist
    r = np.exp(-20.0 * d) + 0.2 * (n_touch >= need) - 0.5 * lost
    return r.astype(np.float32), lost


def episode_success(max_z: np.ndarray, final_pos: np.ndarray, ever_lost: np.ndarray,
                    contact_frac: np.ndarray, plan: Plan, pp: PhysicalParams,
                    offset: np.ndarray | None = None) -> np.ndarray:
    """Same pass/fail logic as the scripted physical test, per environment. ``offset`` [N,3] is
    the per-environment start-position jitter; the place target moves with it."""
    off = np.zeros((len(final_pos), 3)) if offset is None else offset
    z0 = plan.object_init_pos[2]
    lifted = (max_z - z0) >= pp.lift_fraction * pp.lift_m
    err = np.linalg.norm((final_pos - plan.target_pos - off)[:, :2], axis=1)
    placed = (err <= pp.place_tol_m) & (np.abs(final_pos[:, 2] - z0 - off[:, 2]) <= pp.place_tol_m)
    return lifted & placed & ~ever_lost & (contact_frac >= pp.min_contact_fraction)


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Smallest rotation angle (rad) between unit quaternions (wxyz), batched."""
    d = np.abs(np.sum(q1 * q2, axis=-1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1) + 1e-12)
    return 2.0 * np.arccos(np.clip(d, -1.0, 1.0))


def gae(rewards: np.ndarray, values: np.ndarray, last_value: np.ndarray, gamma: float = 0.99,
        lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Generalised advantage estimation. rewards/values: [H, N]; fixed-horizon episodes (the
    final step is terminal, so nothing bootstraps beyond it unless ``last_value`` is non-zero)."""
    H = len(rewards)
    adv = np.zeros_like(rewards)
    nxt, running = last_value, np.zeros_like(last_value)
    for t in reversed(range(H)):
        delta = rewards[t] + gamma * nxt - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
        nxt = values[t]
    return adv, adv + values
