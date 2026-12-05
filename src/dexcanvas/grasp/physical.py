"""Stage 3: physical pick-and-drop test of a reduced-finger configuration in Genesis.

Task, per configuration (removed fingers are deleted from the URDF):
  approach -> close -> lift -> hold -> transport -> place -> release -> settle

* approach: replay the recorded ``urdf_dof_target`` up to the grasp frame ``g``
* close:    hold the grasp-frame target so the fingers squeeze and contact is established
* lift/hold/transport/place: move only the 3 wrist translation DoFs (min-jerk), wrist
  rotation and finger targets stay at their grasp-frame values
* release:  ramp finger targets to 0, then settle and measure

The planner and the pass/fail logic are pure numpy (tested offline). Only ``run_in_genesis``
needs Genesis. PD gains and friction are UNTUNED defaults (see PhysicalParams): if even the
full-hand control run fails, tune those before reading anything into reduced configs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..analysis import finger_of
from ..geometry import rotvec_to_quat_wxyz
from ..model import HAND_DOF_NAMES, Trajectory
from .importance import record_finger_index

PHASES = ("approach", "close", "lift", "hold", "transport", "place", "release", "settle")


# ---------------------------------------------------------------------------
# parameters and results
# ---------------------------------------------------------------------------
@dataclass
class PhysicalParams:
    dt: float = 0.005                  # matches the ~200 Hz recording
    approach_s: float = 0.6            # recorded approach replayed before the grasp frame
    close_s: float = 0.4
    lift_m: float = 0.10
    lift_s: float = 0.8
    hold_s: float = 0.5
    transport_m: float = 0.15          # horizontal move along +x of the world frame
    transport_s: float = 1.0
    place_s: float = 0.8
    release_s: float = 0.4
    settle_s: float = 0.6
    # pass/fail thresholds (starting points)
    min_contact_fraction: float = 0.8  # of carry steps with >= 2 retained fingers touching
    max_slip_m: float = 0.02           # object drift in the hand frame during carry
    max_slip_rad: float = 0.35
    lift_fraction: float = 0.8         # object must rise >= this share of lift_m
    place_tol_m: float = 0.03
    # Genesis gains (untuned)
    kp_trans: float = 3000.0
    kv_trans: float = 150.0
    kp_rot: float = 300.0
    kv_rot: float = 15.0
    kp_finger: float = 40.0
    kv_finger: float = 2.0
    friction: float = 1.0
    object_mass_kg: float | None = None  # None = keep Genesis density-based default


@dataclass
class Plan:
    base_target: np.ndarray        # [N,28] full-hand DoF targets (recorded order)
    object_init_pos: np.ndarray    # [3]
    object_init_rotvec: np.ndarray  # [3]
    phase: np.ndarray              # [N] int index into PHASES
    grasp_frame: int
    target_pos: np.ndarray         # [3] place target for the object
    ground_z: float | None = None  # filled by the runner (needs the mesh)

    def steps(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.phase == PHASES.index(name))


@dataclass
class PhysicalResult:
    fingers: tuple[str, ...]
    contact_stability: float       # fraction of carry steps with >= 2 retained fingers in contact
    slip_m: float                  # max object drift in hand frame during carry
    slip_rad: float
    lift_success: bool
    drop_success: bool             # True = object was DROPPED at some point during the carry
    placed: bool
    place_error_m: float
    notes: list[str] = field(default_factory=list)

    def success(self, p: PhysicalParams) -> bool:
        return (self.lift_success and not self.drop_success and self.placed
                and self.contact_stability >= p.min_contact_fraction
                and self.slip_m <= p.max_slip_m and self.slip_rad <= p.max_slip_rad)


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------
def find_grasp_frame(t: Trajectory, min_fingers: int = 2) -> int:
    """First frame where >= ``min_fingers`` distinct fingers touch the object."""
    c = t.contacts
    fidx = record_finger_index(c)
    need = min(min_fingers, max(len({int(i) for i in fidx if i >= 0}), 1))
    for k in range(t.num_frames):
        recs = list(c.records_at(k))
        if len({int(fidx[r]) for r in recs if fidx[r] >= 0}) >= need:
            return k
    raise ValueError("no frame with enough finger contacts to define a grasp")


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, max(n, 2))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def build_plan(t: Trajectory, p: PhysicalParams, grasp_frame: int | None = None) -> Plan:
    g = find_grasp_frame(t) if grasp_frame is None else grasp_frame
    dt = p.dt
    n = lambda s: max(int(round(s / dt)), 2)

    # approach: sample the recorded targets by TIMESTAMP (the recording is not exactly uniform)
    t_g = t.timestamps_s[g]
    t0 = max(t.timestamps_s[0], t_g - p.approach_s)
    times = np.arange(t0, t_g, dt)
    ks = np.clip(np.searchsorted(t.timestamps_s, times, side="right") - 1, 0, t.num_frames - 1)
    approach = t.urdf_dof_target[ks].astype(np.float64)
    ks = np.append(ks, g)  # keep for object init below
    q_g = t.urdf_dof_target[g].astype(np.float64)

    segs, labels = [approach], [np.full(len(approach), PHASES.index("approach"))]

    def hold(name, s):
        segs.append(np.tile(q_g, (n(s), 1))); labels.append(np.full(n(s), PHASES.index(name)))

    def move(name, s, delta):
        w = _min_jerk(n(s))[:, None]
        seg = np.tile(q_g, (len(w), 1)) + 0.0
        seg[:, :3] = cur[0] + w * delta
        segs.append(seg); labels.append(np.full(len(w), PHASES.index(name)))
        cur[0] = seg[-1, :3]

    hold("close", p.close_s)
    cur = [q_g[:3].copy()]
    move("lift", p.lift_s, np.array([0.0, 0.0, p.lift_m]))
    hold_seg = np.tile(np.r_[cur[0], q_g[3:]], (n(p.hold_s), 1))
    segs.append(hold_seg); labels.append(np.full(len(hold_seg), PHASES.index("hold")))
    move("transport", p.transport_s, np.array([p.transport_m, 0.0, 0.0]))
    move("place", p.place_s, np.array([0.0, 0.0, -p.lift_m]))

    w = _min_jerk(n(p.release_s))[:, None]
    rel = np.tile(np.r_[cur[0], q_g[3:]], (len(w), 1))
    rel[:, 6:] = (1 - w) * q_g[6:]
    segs.append(rel); labels.append(np.full(len(w), PHASES.index("release")))
    st = np.tile(rel[-1], (n(p.settle_s), 1))
    segs.append(st); labels.append(np.full(len(st), PHASES.index("settle")))

    k0 = int(ks[0])
    init_pos = t.object_pos[k0].astype(np.float64)
    return Plan(
        base_target=np.vstack(segs), phase=np.concatenate(labels),
        object_init_pos=init_pos, object_init_rotvec=t.object_rotvec[k0].astype(np.float64),
        grasp_frame=g, target_pos=init_pos + np.array([p.transport_m, 0.0, 0.0]),
    )


def project_targets(plan: Plan, dof_names_kept: list[str]) -> np.ndarray:
    """Drop the DoF columns of removed fingers."""
    cols = [HAND_DOF_NAMES.index(n) for n in dof_names_kept]
    return plan.base_target[:, cols]


# ---------------------------------------------------------------------------
# pure-numpy scoring of a rollout (unit-tested without Genesis)
# ---------------------------------------------------------------------------
def score_rollout(plan: Plan, p: PhysicalParams, fingers: tuple[str, ...],
                  obj_pos: np.ndarray, obj_rotvec: np.ndarray, hand_pos: np.ndarray,
                  hand_rotvec: np.ndarray, n_fingers_touching: np.ndarray) -> PhysicalResult:
    """All inputs are per-step arrays of length N (same indexing as ``plan``)."""
    carry = np.isin(plan.phase, [PHASES.index(x) for x in ("lift", "hold", "transport", "place")])
    notes: list[str] = []

    # object pose in the hand frame: drift of this is slip, independent of hand motion
    Rh = Rotation.from_rotvec(hand_rotvec)
    Ro = Rotation.from_rotvec(obj_rotvec)
    rel_p = Rh.inv().apply(obj_pos - hand_pos)
    rel_R = Rh.inv() * Ro

    lift_idx = plan.steps("lift")
    ref = lift_idx[0]
    d_p = np.linalg.norm(rel_p[carry] - rel_p[ref], axis=1)
    d_r = (rel_R[ref].inv() * rel_R[carry]).magnitude()

    z0 = plan.object_init_pos[2]
    lifted = obj_pos[lift_idx[-1], 2] - z0
    lift_ok = bool(lifted >= p.lift_fraction * p.lift_m)

    # a drop = object leaves the hand (far from where it was in the hand frame) during the carry
    drop = bool(d_p.max() > 0.08 or np.any(obj_pos[carry, 2] < z0 - 0.02))

    final = np.mean(obj_pos[plan.steps("settle")[-5:]], axis=0)
    err = float(np.linalg.norm((final - plan.target_pos)[:2]))
    placed = bool(err <= p.place_tol_m and abs(final[2] - z0) <= p.place_tol_m)

    touching = n_fingers_touching[carry] >= min(2, len(fingers))
    if len(fingers) == 1:
        notes.append("single-finger config: contact stability counts one finger")
    return PhysicalResult(
        fingers=fingers, contact_stability=float(np.mean(touching)),
        slip_m=float(d_p.max()), slip_rad=float(d_r.max()), lift_success=lift_ok,
        drop_success=drop, placed=placed, place_error_m=err, notes=notes)


# ---------------------------------------------------------------------------
# Genesis runner
# ---------------------------------------------------------------------------
def _np(x) -> np.ndarray:
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x)


def count_touching_fingers(hand, obj, link_names: dict[int, str]) -> int:
    """Distinct fingers with a hand link in contact with the object this step."""
    try:
        cont = hand.get_contacts(with_entity=obj)
    except Exception:  # noqa: BLE001 - API differs between Genesis versions
        return -1
    links = _np(cont["link_a"]).reshape(-1)
    valid = cont.get("valid_mask")
    if valid is not None:
        links = links[_np(valid).reshape(-1).astype(bool)]
    names = {link_names.get(int(i), "") for i in links}
    return len({f for n in names if (f := finger_of(n))})


def run_in_genesis(t: Trajectory, plan: Plan, hand_urdf: Path, object_mesh: Path,
                   fingers: tuple[str, ...], removed: tuple[str, ...], work_dir: Path,
                   p: PhysicalParams, show_viewer: bool = False, cpu: bool = False,
                   _scene_cache: dict | None = None) -> PhysicalResult:
    """Run one configuration. Genesis is initialised once per process (``gs.init`` is global)."""
    import genesis as gs
    import trimesh

    from .urdf_edit import remove_fingers

    if not getattr(gs, "_dexcanvas_inited", False):
        gs.init(backend=gs.cpu if cpu else gs.gpu, logging_level="warning")
        gs._dexcanvas_inited = True

    urdf = hand_urdf
    kept_dofs = list(HAND_DOF_NAMES)
    if removed:
        tag = "_".join(removed)
        urdf, kept_dofs = remove_fingers(hand_urdf, removed, hand_urdf.parent / f"mano_hand_no_{tag}.urdf")
    targets = project_targets(plan, kept_dofs)

    # ground plane at the object's lowest point in its initial pose
    mesh = trimesh.load(object_mesh, force="mesh")
    R0 = Rotation.from_rotvec(plan.object_init_rotvec)
    ground_z = float((R0.apply(mesh.vertices) + plan.object_init_pos)[:, 2].min())

    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=p.dt, gravity=(0.0, 0.0, -9.81)),
                     show_viewer=show_viewer)
    scene.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, ground_z)))
    hand = scene.add_entity(gs.morphs.URDF(file=str(urdf), fixed=True))
    kw = dict(file=str(object_mesh), pos=tuple(plan.object_init_pos),
              quat=tuple(rotvec_to_quat_wxyz(plan.object_init_rotvec[None])[0]))
    try:
        obj = scene.add_entity(gs.morphs.Mesh(convexify=True, **kw),
                               material=gs.materials.Rigid(friction=p.friction))
    except Exception:  # noqa: BLE001
        obj = scene.add_entity(gs.morphs.Mesh(**kw))
    scene.build()

    dofs = [hand.get_joint(n).dofs_idx_local[0] for n in kept_dofs]
    kp = np.array([p.kp_trans] * 3 + [p.kp_rot] * 3 + [p.kp_finger] * (len(dofs) - 6))
    kv = np.array([p.kv_trans] * 3 + [p.kv_rot] * 3 + [p.kv_finger] * (len(dofs) - 6))
    hand.set_dofs_kp(kp, dofs)
    hand.set_dofs_kv(kv, dofs)
    hand.set_dofs_position(targets[0].astype(np.float32), dofs)

    link_names = {l.idx: l.name for l in hand.links}
    N = len(targets)
    o_pos, o_quat = np.zeros((N, 3)), np.zeros((N, 4))
    h_pos, h_rv = np.zeros((N, 3)), np.zeros((N, 3))
    touching = np.zeros(N, dtype=int)
    base_dofs = [kept_dofs.index(n) for n in HAND_DOF_NAMES[:6]]

    for i in range(N):
        hand.control_dofs_position(targets[i].astype(np.float32), dofs)
        scene.step()
        o_pos[i] = _np(obj.get_pos()).reshape(3)
        o_quat[i] = _np(obj.get_quat()).reshape(4)
        q = _np(hand.get_dofs_position(dofs)).reshape(-1)
        h_pos[i], h_rv[i] = q[base_dofs[:3]], q[base_dofs[3:]]
        touching[i] = count_touching_fingers(hand, obj, link_names)

    notes = []
    if (touching < 0).any():
        notes.append("Genesis contact query unavailable: contact stability is not measured, set to 1.0")
        touching = np.full(N, 99)
    xyzw = np.concatenate([o_quat[:, 1:], o_quat[:, :1]], axis=1)
    res = score_rollout(plan, p, fingers, o_pos, Rotation.from_quat(xyzw).as_rotvec(), h_pos, h_rv, touching)
    res.notes += notes
    return res
