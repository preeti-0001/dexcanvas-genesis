"""Adapter for datasets that have hand keypoints and object poses but no simulated contacts
(ARCTIC, HRDexDB, ...): turns them into the ``Trajectory`` the rest of the pipeline expects.

What this is, honestly:
  * Contacts are PROXIMITY contacts: a fingertip/joint within ``contact_dist_m`` of the posed
    object surface. Forces do not exist in these datasets; each record gets a unit-magnitude
    force pointing from the joint toward the touched surface. So the force-based geometric
    metrics (opposition, force/torque balance) and ``c_force_*`` features are PROXIES with a
    different meaning than on DexCanvas. Expect a domain gap; the experiment measures it.
  * Labels on external data come from geometry only. There is no robot rollout of these grasps.
  * No MANO layer is used here. You supply 21 hand keypoints per frame in world metres and the
    NAME of each keypoint (``joint_names``). The order is never guessed, because a wrong order
    silently swaps fingers.
  * ARCTIC objects are articulated and bimanual; pick-and-drop of a rigid object is not what
    they show. Use right-hand segments of rigid-object grasps (or lift-like intervals) only.
  * HRDexDB: I could confirm it is MANO-based human grasping of 100 objects (arXiv 2604.14944)
    but not its file layout, so no converter is provided.

Input contract (one ``.npz`` per sequence + one object mesh):
  joints [T,21,3] float   world-frame keypoints, metres
  joint_names [21] str    e.g. dexcanvas.model.KEYPOINT_NAMES order, or your own names
  obj_pos [T,3], obj_rotvec [T,3]   object pose per frame (object frame -> world)
  fps float, category str, action_label str (optional), sequence_id str
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..model import FINGERS, Contacts, Trajectory
from .common import Item


def finger_of_keypoint(name: str) -> str | None:
    n = name.lower()
    return next((f for f in FINGERS if f in n), None)


def proximity_contacts(joints: np.ndarray, joint_names: list[str], obj_points: np.ndarray,
                       obj_pos: np.ndarray, obj_rotvec: np.ndarray, contact_dist_m: float = 0.01,
                       min_frames_fraction: float = 0.0) -> Contacts:
    T = len(joints)
    fing = [finger_of_keypoint(n) for n in joint_names]
    names, force, ptr_pts, pts, frame_ptr = [], [], [0], [], [0]
    R = Rotation.from_rotvec(obj_rotvec)
    for t in range(T):
        world = R[t].apply(obj_points) + obj_pos[t]
        tree = cKDTree(world)
        for j, f in enumerate(fing):
            if f is None:
                continue
            d, idx = tree.query(joints[t, j])
            if d > contact_dist_m:
                continue
            near = tree.query_ball_point(joints[t, j], r=contact_dist_m)
            surface = world[near]
            direction = surface.mean(0) - joints[t, j]
            norm = np.linalg.norm(direction)
            direction = direction / norm if norm > 1e-9 else np.array([0.0, 0.0, -1.0])
            names.append(f"{f}_{joint_names[j]}"); force.append(direction)
            pts.append(surface); ptr_pts.append(ptr_pts[-1] + len(surface))
        frame_ptr.append(len(names))
    return Contacts(np.array(frame_ptr, dtype=np.int64), names,
                    np.array(force, dtype=np.float32).reshape(-1, 3),
                    np.array(ptr_pts, dtype=np.int64),
                    (np.concatenate(pts) if pts else np.zeros((0, 3))).astype(np.float32),
                    point_key="proximity", point_fields=("proximity",))


def sequence_to_trajectory(npz: dict, obj_points: np.ndarray, contact_dist_m: float = 0.01,
                           dataset: str = "external") -> Trajectory:
    joints = np.asarray(npz["joints"], dtype=np.float64)
    T = len(joints)
    names = [str(n) for n in npz["joint_names"]]
    if len(names) != joints.shape[1]:
        raise ValueError("joint_names must have one entry per keypoint")
    if sum(finger_of_keypoint(n) is not None for n in names) < 10:
        raise ValueError("joint_names do not identify fingers (need 'thumb'/'index'/... in the names)")
    fps = float(npz["fps"])
    c = proximity_contacts(joints, names, obj_points, np.asarray(npz["obj_pos"]), np.asarray(npz["obj_rotvec"]),
                           contact_dist_m)
    z = np.zeros
    return Trajectory(
        trajectory_id=f"{dataset}_{npz.get('sequence_id', 'seq')}", action_label=str(npz.get("action_label", "")) or None,
        num_frames=T, frame_rate_hz=fps, timestamps_s=np.arange(T) / fps, mano_shape=z(10),
        hand_pos=joints[:, 0], hand_rotvec=z((T, 3)), mano_pose=z((T, 48)), joint_positions=joints,
        urdf_dof=z((T, 28)), urdf_dof_target=z((T, 28)), object_category=str(npz["category"]),
        object_pos=np.asarray(npz["obj_pos"]), object_rotvec=np.asarray(npz["obj_rotvec"]), contacts=c)


class NpzSource:
    """Folder of sequence ``.npz`` files + ``meshes/<category>.(obj|stl|ply)``."""

    def __init__(self, folder: Path, dataset: str, contact_dist_m: float = 0.01, n_points: int = 2048):
        self.folder, self.name, self.d, self.n = Path(folder), dataset, contact_dist_m, n_points

    def items(self, ids: Iterable[str] | None = None) -> Iterator[Item]:
        from ..ml.features import sample_surface_points
        for p in sorted(self.folder.glob("*.npz")):
            if ids is not None and p.stem not in set(ids):
                continue
            z = dict(np.load(p, allow_pickle=False))
            cat = str(z["category"])
            mesh = next(iter((self.folder / "meshes").glob(f"{cat}.*")), None)
            if mesh is None:
                raise FileNotFoundError(f"no mesh for category {cat!r} in {self.folder / 'meshes'}")
            pts = sample_surface_points(mesh, self.n)
            z.setdefault("sequence_id", p.stem)
            yield Item(sequence_to_trajectory(z, pts, self.d, self.name), pts, mesh, None, self.name)
