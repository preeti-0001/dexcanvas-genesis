"""Batched Genesis pick-and-drop environment for ONE finger configuration.

Fingers not in the configuration are deleted from the URDF (same as the physical test in
``grasp/physical.py``), so the policy cannot use them and they cannot collide with the object.
Episodes have a fixed horizon, so all environments reset together.

NOT executed in the build sandbox (no Genesis there). Batched-API details that may need
adjusting for your Genesis version are isolated in ``_batched_*`` helpers and marked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..analysis import finger_of
from ..geometry import rotvec_to_quat_wxyz
from ..grasp.physical import PhysicalParams, Plan
from ..grasp.urdf_edit import remove_fingers
from ..interface import FingerConfig
from ..model import HAND_DOF_NAMES
from . import spec as S


def _np(x) -> np.ndarray:
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x)


class PickDropEnv:
    def __init__(self, plan: Plan, hand_urdf: Path, object_mesh: Path, config: FingerConfig,
                 pp: PhysicalParams, obj_desc: np.ndarray, n_envs: int = 64, stride: int = 10,
                 cpu: bool = False, show_viewer: bool = False, work_dir: Path | None = None,
                 rand_pos_m: float = 0.01, seed: int = 0):
        import genesis as gs
        import trimesh

        self.gs, self.plan, self.config, self.pp = gs, plan, config, pp
        self.n, self.desc = n_envs, obj_desc.astype(np.float32)
        self.ep = S.make_episode(plan, stride)
        self.mask5 = config.mask()
        self.kept = S.kept_idx(config)
        self.need = min(2, len(config))
        self.rand_pos_m, self.rng = rand_pos_m, np.random.default_rng(seed)

        if not getattr(gs, "_dexcanvas_inited", False):
            gs.init(backend=gs.cpu if cpu else gs.gpu, logging_level="warning")
            gs._dexcanvas_inited = True

        urdf, kept_names = hand_urdf, list(HAND_DOF_NAMES)
        if config.removed:
            tag = "_".join(config.removed)
            urdf, kept_names = remove_fingers(hand_urdf, config.removed,
                                              Path(hand_urdf).parent / f"mano_hand_no_{tag}.urdf")
        assert [HAND_DOF_NAMES[i] for i in self.kept] == kept_names, "kept-DoF order mismatch"

        mesh = trimesh.load(object_mesh, force="mesh")
        R0 = Rotation.from_rotvec(plan.object_init_rotvec)
        ground = float((R0.apply(mesh.vertices) + plan.object_init_pos)[:, 2].min())
        self._oquat0 = rotvec_to_quat_wxyz(plan.object_init_rotvec[None])[0]

        self.scene = gs.Scene(sim_options=gs.options.SimOptions(dt=pp.dt, gravity=(0.0, 0.0, -9.81)),
                              show_viewer=show_viewer)
        self.scene.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, ground)))
        self.hand = self.scene.add_entity(gs.morphs.URDF(file=str(urdf), fixed=True))
        kw = dict(file=str(object_mesh), pos=tuple(plan.object_init_pos), quat=tuple(self._oquat0))
        try:
            self.obj = self.scene.add_entity(gs.morphs.Mesh(convexify=True, **kw),
                                             material=gs.materials.Rigid(friction=pp.friction))
        except Exception:  # noqa: BLE001
            self.obj = self.scene.add_entity(gs.morphs.Mesh(**kw))
        self.scene.build(n_envs=n_envs)                                  # batched scene

        self.dofs = [self.hand.get_joint(nm).dofs_idx_local[0] for nm in kept_names]
        D = len(self.dofs)
        kp = np.array([pp.kp_trans] * 3 + [pp.kp_rot] * 3 + [pp.kp_finger] * (D - 6))
        kv = np.array([pp.kv_trans] * 3 + [pp.kv_rot] * 3 + [pp.kv_finger] * (D - 6))
        self.hand.set_dofs_kp(kp, self.dofs)
        self.hand.set_dofs_kv(kv, self.dofs)
        lo, hi = self._limits()
        self.lo, self.hi = lo, hi
        self.kp, self.kv = kp, kv
        self.finger_cols = np.array([i for i, k in enumerate(self.kept) if S.DOF_FINGER[k] >= 0])
        self.link_names = {l.idx: l.name for l in self.hand.links}
        self._warned_contacts = False
        self.reset()

    # -- Genesis batched helpers (adjust here if your version differs) -----------------------
    def _limits(self):
        lo, hi = self.hand.get_dofs_limit(self.dofs)
        lo, hi = _np(lo).reshape(-1), _np(hi).reshape(-1)
        wide = ~np.isfinite(lo) | ~np.isfinite(hi)
        lo[wide], hi[wide] = -1e3, 1e3
        return lo, hi

    def _batched_set_hand(self, q: np.ndarray) -> None:
        self.hand.set_dofs_position(q.astype(np.float32), self.dofs)

    def _batched_state(self):
        q = _np(self.hand.get_dofs_position(self.dofs)).reshape(self.n, -1)
        pos = _np(self.obj.get_pos()).reshape(self.n, 3)
        quat = _np(self.obj.get_quat()).reshape(self.n, 4)
        return q, pos, quat

    def _touching(self) -> np.ndarray:
        """Distinct fingers touching the object, per environment; -1 if the query is unavailable."""
        try:
            c = self.hand.get_contacts(with_entity=self.obj)
            links = _np(c["link_a"]).reshape(self.n, -1)
            valid = c.get("valid_mask")
            valid = np.ones_like(links, bool) if valid is None else _np(valid).reshape(self.n, -1).astype(bool)
            out = np.zeros(self.n, dtype=int)
            for e in range(self.n):
                names = {self.link_names.get(int(i), "") for i in links[e][valid[e]]}
                out[e] = len({f for nm in names if (f := finger_of(nm))})
            return out
        except Exception as exc:  # noqa: BLE001
            if not self._warned_contacts:
                print(f"[env] contact query failed ({type(exc).__name__}); contact terms disabled")
                self._warned_contacts = True
            return np.full(self.n, -1)

    # -- gym-like API ---------------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        self.scene.reset()
        q0 = self.ep.q0[self.kept]
        self._batched_set_hand(np.tile(q0, (self.n, 1)))
        self.offset = np.zeros((self.n, 3))
        self.offset[:, :2] = self.rng.uniform(-1, 1, (self.n, 2)) * self.rand_pos_m   # start jitter
        self.obj.set_pos((self.plan.object_init_pos + self.offset).astype(np.float32))
        self.obj.set_quat(np.tile(self._oquat0, (self.n, 1)).astype(np.float32))
        self.target = np.tile(q0, (self.n, 1))
        self.t = 0
        self.max_z = np.full(self.n, -np.inf)
        self.ever_lost = np.zeros(self.n, bool)
        self.contact_steps = np.zeros(self.n)
        self.effort = np.zeros(self.n)           # finger actuator work proxy, J
        self.act_delta = np.zeros(self.n)        # sum of |a_t - a_{t-1}| over kept DoFs (jerk proxy)
        self._prev_a = np.zeros((self.n, len(self.kept)))
        self._prev_q = np.tile(q0, (self.n, 1))
        return self._obs()

    def _obs(self) -> np.ndarray:
        q, pos, quat = self._batched_state()
        self._last = (q, pos, quat)
        ref = self.ep.ref_obj[min(self.t + 1, self.ep.horizon)] + self.offset
        return S.build_obs(S.pad(q, self.kept), S.pad(self.target, self.kept), pos, quat, ref,
                           self.mask5, np.full(self.n, self.t / self.ep.horizon), self.desc)

    def step(self, action: np.ndarray):
        """action [N,28] in [-1,1]; entries for removed DoFs are ignored."""
        a_n = np.clip(action, -1, 1)[:, self.kept]
        self.target = np.clip(self.target + a_n * S.SCALE[self.kept], self.lo, self.hi)
        self.act_delta += np.abs(a_n - self._prev_a).sum(1)
        self._prev_a = a_n
        self.hand.control_dofs_position(self.target.astype(np.float32), self.dofs)
        for _ in range(self.ep.stride):
            self.scene.step()
        self.t += 1
        q_now = _np(self.hand.get_dofs_position(self.dofs)).reshape(self.n, -1)
        dt = self.pp.dt * self.ep.stride
        dq = (q_now - self._prev_q) / dt                       # PD torque proxy: kp (target-q) - kv dq
        tau = self.kp * (self.target - q_now) - self.kv * dq
        fc = self.finger_cols
        self.effort += np.abs(tau[:, fc] * dq[:, fc]).sum(1) * dt   # mechanical work of the fingers
        self._prev_q = q_now

        obs = self._obs()
        _, pos, _ = self._last
        touch = self._touching()
        touch_ok = np.where(touch < 0, self.need, touch)          # query unavailable -> neutral
        ref = self.ep.ref_obj[min(self.t, self.ep.horizon)] + self.offset
        reward, lost = S.step_reward(pos, ref, touch_ok, self.need)
        self.max_z = np.maximum(self.max_z, pos[:, 2])
        self.ever_lost |= lost
        self.contact_steps += touch_ok >= self.need
        done = self.t >= self.ep.horizon
        info = {}
        if done:
            cf = self.contact_steps / self.ep.horizon
            info["success"] = S.episode_success(self.max_z, pos, self.ever_lost, cf, self.plan, self.pp,
                                                self.offset)
            _, _, quat = self._last
            info["pose_err_m"] = np.linalg.norm(pos - self.plan.target_pos - self.offset, axis=1)
            info["rot_err_rad"] = S.quat_angle(quat, np.tile(self._oquat0, (self.n, 1)))
            info["contact_frac"] = cf
            info["effort_j"] = self.effort
            info["act_jerk"] = self.act_delta / self.ep.horizon
        return obs, reward, done, info


class MultiEnv:
    """Several finger configurations trained together; observations carry the mask, so one
    network handles the concatenated batch. All sub-environments share one horizon."""

    def __init__(self, envs: list[PickDropEnv]):
        assert len({e.ep.horizon for e in envs}) == 1
        self.envs, self.ep = envs, envs[0].ep
        self.sizes = [e.n for e in envs]
        self.n = sum(self.sizes)

    def reset(self):
        return np.concatenate([e.reset() for e in self.envs])

    def step(self, action):
        outs, i = [], 0
        for e in self.envs:
            outs.append(e.step(action[i:i + e.n])); i += e.n
        obs = np.concatenate([o[0] for o in outs]); rew = np.concatenate([o[1] for o in outs])
        done = outs[0][2]
        info = {k: np.concatenate([o[3][k] for o in outs]) for k in outs[0][3]} if done else {}
        return obs, rew, done, info
