"""Remote trajectory loader.

Flow for ``load("traj_00012345")``:

1. ``data/manifest.json`` (348 kB, cached) -> ShardIndex -> (shard path, row)
2. open the shard through the backend and read **only the row group that holds
   the row** (Parquet footer + one group, via HTTP range reads). If range reads
   fail, download the ~100 MB shard into the temp cache instead.
3. convert that single row into a ``Trajectory`` of numpy arrays
4. cache the small result so reloading is instant and offline.
"""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np

from .backends import HfFsBackend
from .cache import TempCache
from .config import Settings
from .index import ShardIndex, format_id, parse_id
from .model import Contacts, Trajectory

MANIFEST_REL = "data/manifest.json"

# Point-position field names are not spelled out in DATA_SCHEMA.md ("contact points
# containing normal force and positions"), so discover the key instead of guessing one.
_POINT_HINTS = ("pos", "point", "xyz", "location")


# ---------------------------------------------------------------------------
# pure conversion (unit-testable without pyarrow or network)
# ---------------------------------------------------------------------------
def _point_xyz(point: Any, key: str | None) -> tuple[np.ndarray, str]:
    if not isinstance(point, dict):
        arr = np.asarray(point, dtype=np.float32).reshape(-1)
        if arr.size != 3:
            raise ValueError(f"contact point is not a 3-vector: {point!r}")
        return arr, "<raw>"
    if key is None:
        cands = [k for k, v in point.items()
                 if any(h in k.lower() for h in _POINT_HINTS)
                 and v is not None and np.asarray(v).size == 3]
        if not cands:
            raise ValueError(
                "Could not find a 3-vector position field in a contact point. "
                f"Fields present: {sorted(point)}. Run `dexcanvas info <id>` and set "
                "POINT_KEY in loader.py."
            )
        # prefer world-frame coordinates when several frames are provided
        cands.sort(key=lambda k: ("world" not in k.lower(), k))
        key = cands[0]
    return np.asarray(point[key], dtype=np.float32).reshape(3), key


def parse_contacts(raw: list, num_frames: int) -> Contacts:
    frame_ptr = [0]
    names: list[str] = []
    forces: list[Any] = []
    point_ptr = [0]
    pts: list[np.ndarray] = []
    key: str | None = None
    fields: tuple[str, ...] = ()
    for t in range(num_frames):
        for c in raw[t] or []:
            names.append(c["joint_name"])
            forces.append(c["total_force_world_n"])
            for p in c.get("points") or []:
                xyz, key = _point_xyz(p, key)
                if isinstance(p, dict) and not fields:
                    fields = tuple(sorted(p))
                pts.append(xyz)
            point_ptr.append(len(pts))
        frame_ptr.append(len(names))
    return Contacts(
        frame_ptr=np.asarray(frame_ptr, dtype=np.int64),
        joint_name=names,
        force_world=np.asarray(forces, dtype=np.float32).reshape(-1, 3),
        point_ptr=np.asarray(point_ptr, dtype=np.int64),
        points=np.asarray(pts, dtype=np.float32).reshape(-1, 3),
        point_key=key or "",
        point_fields=fields,
    )


def row_to_trajectory(row: dict) -> Trajectory:
    T = int(row["num_frames"])
    if len(row["hands"]) != 1 or len(row["objects"]) != 1:
        raise ValueError("expected exactly one hand and one object per trajectory")
    hand, obj = row["hands"][0], row["objects"][0]

    def arr(x, *shape):
        a = np.asarray(x, dtype=np.float32)
        if shape and a.shape != (T, *shape):
            raise ValueError(f"unexpected shape {a.shape}, wanted {(T, *shape)}")
        return a

    return Trajectory(
        trajectory_id=row["trajectory_id"],
        action_label=row.get("action_label"),
        num_frames=T,
        frame_rate_hz=float(row["frame_rate_hz"]),
        timestamps_s=np.asarray(row["timestamps_s"], dtype=np.float64),
        mano_shape=np.asarray(hand["mano_shape"], dtype=np.float64),
        hand_pos=arr(hand["global_position_world_m"], 3),
        hand_rotvec=arr(hand["global_rotation_world_rotvec_rad"], 3),
        mano_pose=arr(hand["mano_pose_rotvec_rad"], 48),
        joint_positions=arr(hand["joint_positions_world_m"], 21, 3),
        urdf_dof=arr(hand["urdf_dof"], 28),
        urdf_dof_target=arr(hand["urdf_dof_target"], 28),
        object_category=obj["category"],
        object_pos=arr(obj["position_world_m"], 3),
        object_rotvec=arr(obj["rotation_world_rotvec_rad"], 3),
        contacts=parse_contacts(row["contacts"], T),
    )


# ---------------------------------------------------------------------------
# remote access
# ---------------------------------------------------------------------------
class TrajectoryLoader:
    def __init__(self, backend: HfFsBackend, cache: TempCache, settings: Settings):
        self.backend, self.cache, self.settings = backend, cache, settings
        self._index: ShardIndex | None = None

    # -- index ---------------------------------------------------------------
    def manifest(self) -> dict:
        p = self.cache.ensure(MANIFEST_REL, lambda dest: self.backend.download(MANIFEST_REL, dest))
        return json.loads(p.read_text())

    @property
    def index(self) -> ShardIndex:
        if self._index is None:
            self._index = ShardIndex.from_manifest(self.manifest())
        return self._index

    # -- parquet access ------------------------------------------------------
    def _open_range(self, shard_rel: str):
        import pyarrow.parquet as pq

        fh = self.backend.open(shard_rel)
        try:
            return pq.ParquetFile(fh, pre_buffer=True)
        except TypeError:  # older pyarrow without pre_buffer
            return pq.ParquetFile(fh)

    def _open_downloaded(self, shard_rel: str):
        import pyarrow.parquet as pq

        local = self.cache.ensure(shard_rel, lambda dest: self.backend.download(shard_rel, dest))
        return pq.ParquetFile(local)

    def open_shard(self, shard_rel: str):
        mode = self.settings.shard_mode
        if mode == "download":
            return self._open_downloaded(shard_rel)
        if mode == "range":
            return self._open_range(shard_rel)
        try:
            return self._open_range(shard_rel)
        except Exception as exc:  # noqa: BLE001 - any transport problem -> fall back
            print(f"[loader] range read failed ({type(exc).__name__}: {exc}); "
                  f"downloading {shard_rel} instead")
            return self._open_downloaded(shard_rel)

    @staticmethod
    def read_row(pf, row: int) -> dict:
        seen = 0
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if row < seen + n:
                return pf.read_row_group(g).slice(row - seen, 1).to_pylist()[0]
            seen += n
        raise IndexError(f"row {row} out of range ({seen} rows)")

    # -- public API ----------------------------------------------------------
    def load(self, trajectory_id: int | str) -> Trajectory:
        n = parse_id(trajectory_id)
        tid = format_id(n)
        rel = f"trajectories/{tid}.pkl"
        if self.cache.has(rel):  # locally produced by this tool; not downloaded data
            with open(self.cache.path(rel), "rb") as fh:
                traj = pickle.load(fh)  # noqa: S301
            self.cache.ensure(rel, lambda _p: None)  # refresh LRU timestamp
            return traj

        shard_rel, row_no = self.index.locate(n)
        pf = self.open_shard(shard_rel)
        row = self.read_row(pf, row_no)
        if row["trajectory_id"] != tid:
            raise RuntimeError(f"index mismatch: wanted {tid}, shard row holds {row['trajectory_id']}")
        traj = row_to_trajectory(row)
        self.cache.put_bytes(rel, pickle.dumps(traj, protocol=4))
        return traj

    def browse_shard(self, shard_no: int) -> list[dict]:
        """Cheap overview of one shard (id, action, frames, object) for exploring demos."""
        pf = self.open_shard(self.index.shard_path(shard_no))
        rows = pf.read(columns=["trajectory_id", "action_label", "num_frames", "objects"]).to_pylist()
        return [{"id": r["trajectory_id"], "action": r["action_label"],
                 "frames": r["num_frames"], "object": r["objects"][0]["category"]} for r in rows]
