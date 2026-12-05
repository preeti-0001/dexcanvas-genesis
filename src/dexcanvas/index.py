"""Trajectory ID -> (shard, row) lookup from ``data/manifest.json``.

IDs are ``traj_########`` (1-based) and consecutive inside each shard, but shards
are not uniformly 128 rows (e.g. shard 42 has 49), so the lookup uses the
manifest's first/last IDs rather than ``(n - 1) // 128``.
"""

from __future__ import annotations

import re
from bisect import bisect_right

_ID_RE = re.compile(r"(?:traj_)?0*(\d+)")


def parse_id(x: int | str) -> int:
    if isinstance(x, int):
        return x
    m = _ID_RE.fullmatch(str(x).strip())
    if not m:
        raise ValueError(f"not a trajectory id: {x!r} (expected traj_00000001 or 1)")
    return int(m.group(1))


def format_id(n: int) -> str:
    return f"traj_{n:08d}"


class ShardIndex:
    def __init__(self, shards: list[dict]):
        self.paths = [s["path"] for s in shards]
        self.starts = [parse_id(s["first_trajectory_id"]) for s in shards]
        self.ends = [parse_id(s["last_trajectory_id"]) for s in shards]
        self.rows = [int(s["rows"]) for s in shards]
        if self.starts != sorted(self.starts):
            raise ValueError("manifest shards are not sorted by trajectory id")

    @classmethod
    def from_manifest(cls, manifest: dict) -> "ShardIndex":
        return cls(manifest["shards"])

    @property
    def num_shards(self) -> int:
        return len(self.paths)

    @property
    def num_trajectories(self) -> int:
        return sum(self.rows)

    def locate(self, tid: int | str) -> tuple[str, int]:
        n = parse_id(tid)
        i = bisect_right(self.starts, n) - 1
        if i < 0 or n > self.ends[i]:
            raise KeyError(f"{format_id(n)} is not in the manifest (valid: 1..{self.ends[-1]})")
        return self.paths[i], n - self.starts[i]

    def shard_path(self, shard_no: int) -> str:
        return self.paths[shard_no]
