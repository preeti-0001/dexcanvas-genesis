"""Shared fixtures: a fake backend over a local directory and a synthetic trajectory row."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest


class FakeBackend:
    """Same interface as HfFsBackend, but backed by a local directory."""

    name = "fake"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.downloads: list[str] = []

    def download(self, rel: str, dest: Path) -> None:
        self.downloads.append(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / rel, dest)

    def open(self, rel: str):
        return open(self.root / rel, "rb")

    def find(self, rel: str) -> list[str]:
        return [str(p.relative_to(self.root)) for p in (self.root / rel).rglob("*") if p.is_file()]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def remote(tmp_path) -> FakeBackend:
    root = tmp_path / "remote"
    (root / "assets/hands/hand_shape_01/meshes").mkdir(parents=True)
    (root / "assets/hands/hand_shape_02/meshes").mkdir(parents=True)
    (root / "assets/objects/cube1").mkdir(parents=True)

    def put(rel: str, data: bytes) -> dict:
        (root / rel).write_bytes(data)
        return {"path": rel, "bytes": len(data), "sha256": _sha(data)}

    hands = []
    for sid, beta0 in (("hand_shape_01", -0.5), ("hand_shape_02", 0.1)):
        files = []
        for name, data in (("mano_hand.urdf", b"<robot/>"), ("meshes/palm.stl", b"stl")):
            f = put(f"assets/hands/{sid}/{name}", data)
            files.append({"path": name, "bytes": f["bytes"], "sha256": f["sha256"]})
        hands.append({"shape_id": sid, "mano_shape": [beta0] + [0.0] * 9, "files": files,
                      "joint_names": []})
    cube = put("assets/objects/cube1/mesh.stl", b"cube")
    (root / "assets/manifest.json").write_text(json.dumps({
        "hands": hands,
        "objects": [{"category": "cube1", "mesh": "objects/cube1/mesh.stl", "triangles": 12,
                     "bytes": cube["bytes"], "sha256": cube["sha256"]}]}))

    shards = [
        {"path": "data/train-00000.parquet", "rows": 128, "first_trajectory_id": "traj_00000001",
         "last_trajectory_id": "traj_00000128"},
        {"path": "data/train-00001.parquet", "rows": 49, "first_trajectory_id": "traj_00000129",
         "last_trajectory_id": "traj_00000177"},
        {"path": "data/train-00002.parquet", "rows": 128, "first_trajectory_id": "traj_00000178",
         "last_trajectory_id": "traj_00000305"},
    ]
    (root / "data").mkdir()
    (root / "data/manifest.json").write_text(json.dumps({"shards": shards}))
    return FakeBackend(root)


def make_row(T: int = 40, hz: float = 200.0, with_contacts: bool = True) -> dict:
    """A synthetic trajectory row shaped exactly like DATA_SCHEMA.md."""
    rng = np.random.default_rng(0)
    ts = (np.arange(T) / hz).tolist()
    obj_pos = np.zeros((T, 3)); obj_pos[:, 0] = np.linspace(0, 0.05, T)
    hand_pos = np.tile([0.0, 0.0, 0.2], (T, 1))
    kp = hand_pos[:, None, :] + rng.normal(0, 0.03, (T, 21, 3))
    dof = np.zeros((T, 28)); dof[:, :3] = hand_pos
    contacts = []
    for t in range(T):
        if with_contacts and t >= T // 2:
            contacts.append([
                {"hand_id": 0, "object_id": 0, "joint_name": "index4",
                 "total_force_world_n": [0.0, 0.0, 1.5],
                 "points": [{"position_world_m": [0.01 + obj_pos[t, 0], 0.0, 0.025], "normal_force_n": 1.5}]},
                {"hand_id": 0, "object_id": 0, "joint_name": "thumb3",
                 "total_force_world_n": [0.0, 0.0, -1.5],
                 "points": [{"position_world_m": [-0.01 + obj_pos[t, 0], 0.0, -0.025], "normal_force_n": 1.5},
                            {"position_world_m": [-0.01 + obj_pos[t, 0], 0.01, -0.025], "normal_force_n": 0.5}]},
            ])
        else:
            contacts.append([])
    return {
        "trajectory_id": "traj_00000042", "action_label": "palmar_pinch", "frame_rate_hz": hz,
        "num_frames": T, "timestamps_s": ts,
        "hands": [{"hand_id": 0, "side": "right", "mano_shape": [-0.5] + [0.0] * 9,
                   "global_position_world_m": hand_pos.tolist(),
                   "global_rotation_world_rotvec_rad": np.zeros((T, 3)).tolist(),
                   "mano_pose_rotvec_rad": np.zeros((T, 48)).tolist(),
                   "joint_positions_world_m": kp.tolist(),
                   "urdf_dof": dof.tolist(), "urdf_dof_target": dof.tolist()}],
        "objects": [{"object_id": 0, "category": "cube1", "position_world_m": obj_pos.tolist(),
                     "rotation_world_rotvec_rad": np.zeros((T, 3)).tolist()}],
        "contacts": contacts,
    }


@pytest.fixture
def row() -> dict:
    return make_row()
