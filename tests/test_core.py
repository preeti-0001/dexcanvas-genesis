from __future__ import annotations

import os
import time

import numpy as np
import pytest

from conftest import make_row
from dexcanvas.analysis import finger_of, grasp_summary
from dexcanvas.assets import AssetStore
from dexcanvas.cache import TempCache
from dexcanvas.geometry import PlaybackClock, rotation_angle_between, rotvec_to_quat_wxyz
from dexcanvas.index import ShardIndex, format_id, parse_id
from dexcanvas.loader import TrajectoryLoader, parse_contacts, row_to_trajectory
from dexcanvas.config import Settings
from dexcanvas.validate import check_trajectory


# ---- ids and shard index -----------------------------------------------------
def test_parse_format_id():
    assert parse_id("traj_00000042") == 42 and parse_id(42) == 42 and parse_id("42") == 42
    assert format_id(7) == "traj_00000007"
    with pytest.raises(ValueError):
        parse_id("hello")


def test_shard_locate_handles_uneven_shards(remote):
    import json
    idx = ShardIndex.from_manifest(json.loads((remote.root / "data/manifest.json").read_text()))
    assert idx.locate("traj_00000001") == ("data/train-00000.parquet", 0)
    assert idx.locate(128) == ("data/train-00000.parquet", 127)
    assert idx.locate(129) == ("data/train-00001.parquet", 0)
    assert idx.locate(177) == ("data/train-00001.parquet", 48)   # the short 49-row shard
    assert idx.locate(178) == ("data/train-00002.parquet", 0)   # naive (n-1)//128 would say shard 1
    with pytest.raises(KeyError):
        idx.locate(306)


# ---- cache -------------------------------------------------------------------
def test_cache_ensure_atomic_and_safe(tmp_path):
    c = TempCache(tmp_path / "c", max_bytes=10**6)

    def boom(dest):
        dest.write_bytes(b"partial")
        raise IOError("network died")

    with pytest.raises(IOError):
        c.ensure("a/b.bin", boom)
    assert not c.has("a/b.bin")                       # no corrupt entry
    assert not list((tmp_path / "c").rglob("*.part"))  # and no leftovers
    with pytest.raises(ValueError):
        c.path("../escape")


def test_cache_lru_eviction_spares_pinned(tmp_path):
    c = TempCache(tmp_path / "c", max_bytes=250)
    for name in ("old", "mid"):
        c.ensure(name, lambda d: d.write_bytes(b"x" * 100))
        os.utime(c.path(name), (time.time() - (1000 if name == "old" else 500),) * 2)
    c._pinned.clear()
    c.ensure("new", lambda d: d.write_bytes(b"x" * 100))   # 300 B > 250 B cap
    assert not c.has("old") and c.has("mid") and c.has("new")
    # pinned files survive even when over the cap
    c.ensure("big", lambda d: d.write_bytes(b"x" * 500))
    assert c.has("big") and c.has("new")


# ---- assets ------------------------------------------------------------------
def test_asset_store_matches_shape_and_verifies_hash(remote, tmp_path):
    store = AssetStore(remote, TempCache(tmp_path / "c", 10**9))
    shape, dist = store.match_hand_shape(np.array([-0.49] + [0.0] * 9))
    assert shape == "hand_shape_01" and dist < 0.02
    urdf = store.hand_urdf(shape)
    assert urdf.name == "mano_hand.urdf" and (urdf.parent / "meshes/palm.stl").exists()  # relative refs resolve
    assert store.object_mesh("cube1").read_bytes() == b"cube"

    n = len(remote.downloads)
    store.hand_urdf(shape)
    assert len(remote.downloads) == n                      # second call is served from cache


def test_asset_store_rejects_corrupt_download(remote, tmp_path):
    (remote.root / "assets/objects/cube1/mesh.stl").write_bytes(b"tampered")
    # size differs from manifest -> must be refused and nothing cached
    cache = TempCache(tmp_path / "c", 10**9)
    store = AssetStore(remote, cache)
    with pytest.raises(IOError):
        store.object_mesh("cube1")
    assert not cache.has("assets/objects/cube1/mesh.stl")


# ---- trajectory conversion ---------------------------------------------------
def test_row_to_trajectory_shapes_and_contacts(row):
    t = row_to_trajectory(row)
    assert t.num_frames == 40 and t.urdf_dof.shape == (40, 28) and t.joint_positions.shape == (40, 21, 3)
    c = t.contacts
    assert c.num_records == 40  # 20 frames x 2 records
    assert len(c.points) == 60  # 20 frames x (1 + 2) points
    assert c.point_key == "position_world_m"
    assert list(c.records_at(0)) == [] and len(c.records_at(25)) == 2
    assert c.points_of(c.records_at(25)[1]).shape == (2, 3)
    assert c.point_frames().min() == 20 and len(c.point_frames()) == len(c.points)


def test_contact_point_key_discovery_prefers_world_frame():
    raw = [[{"joint_name": "index4", "total_force_world_n": [0, 0, 1],
             "points": [{"position_object_m": [9, 9, 9], "position_world_m": [1, 2, 3], "normal_force_n": 1.0}]}]]
    c = parse_contacts(raw, 1)
    assert c.point_key == "position_world_m" and c.points[0].tolist() == [1, 2, 3]


def test_contact_point_without_position_gives_actionable_error():
    raw = [[{"joint_name": "index4", "total_force_world_n": [0, 0, 1], "points": [{"normal_force_n": 1.0}]}]]
    with pytest.raises(ValueError, match="Fields present"):
        parse_contacts(raw, 1)


def test_bad_shapes_rejected(row):
    row["hands"][0]["urdf_dof"] = np.zeros((40, 27)).tolist()
    with pytest.raises(ValueError):
        row_to_trajectory(row)


class _FakePF:
    """Stand-in for pyarrow ParquetFile with uneven row groups."""

    def __init__(self, groups):
        self.groups = groups
        self.num_row_groups = len(groups)
        outer = self

        class _Meta:
            def row_group(self, g):
                return type("RG", (), {"num_rows": len(outer.groups[g])})()

        self.metadata = _Meta()

    def read_row_group(self, g):
        grp = self.groups[g]
        return type("T", (), {"slice": lambda s, off, n: type("S", (), {"to_pylist": lambda _s: grp[off:off + n]})()})()


def test_read_row_walks_row_groups():
    pf = _FakePF([["a", "b"], ["c"], ["d", "e", "f"]])
    assert [TrajectoryLoader.read_row(pf, i) for i in range(6)] == list("abcdef")
    with pytest.raises(IndexError):
        TrajectoryLoader.read_row(pf, 6)


def test_loader_caches_trajectory_and_serves_offline(remote, tmp_path, row):
    cache = TempCache(tmp_path / "c", 10**9)
    loader = TrajectoryLoader(remote, cache, Settings(cache_dir=tmp_path))
    loader.open_shard = lambda rel: _FakePF([[row] * 128])  # id 42 sits at row 41 of shard 0
    t = loader.load("traj_00000042")
    assert t.object_category == "cube1"
    loader.open_shard = lambda rel: (_ for _ in ()).throw(AssertionError("should not hit the network"))
    assert loader.load(42).trajectory_id == "traj_00000042"  # served from the temp cache


def test_loader_detects_index_mismatch(remote, tmp_path, row):
    loader = TrajectoryLoader(remote, TempCache(tmp_path / "c", 10**9), Settings(cache_dir=tmp_path))
    loader.open_shard = lambda rel: _FakePF([[row] * 128])   # every row says traj_00000042
    with pytest.raises(RuntimeError, match="index mismatch"):
        loader.load("traj_00000043")   # row 42 holds id 42, not 43 -> must refuse, not silently replay it


# ---- geometry and timing -----------------------------------------------------
def test_quaternion_convention_is_wxyz():
    q = rotvec_to_quat_wxyz(np.array([[0.0, 0.0, np.pi / 2]]))[0]   # 90 deg about z
    assert q[0] == pytest.approx(np.cos(np.pi / 4), abs=1e-6)       # w first
    assert q[3] == pytest.approx(np.sin(np.pi / 4), abs=1e-6)       # z last
    assert rotation_angle_between(np.zeros((1, 3)), np.array([[0, 0, 1.0]]))[0] == pytest.approx(1.0)


def test_clock_follows_timestamps_not_frame_rate():
    ts = np.array([0.0, 0.1, 0.2, 1.0, 1.1])          # a dropout gap between frame 2 and 3
    clk = PlaybackClock(ts, speed=1.0)
    assert clk.frame_at(0.0) == 0 and clk.frame_at(0.15) == 1
    assert clk.frame_at(0.9) == 2                      # still holding frame 2 during the gap
    assert clk.frame_at(1.05) == 3 and clk.frame_at(1.1) == 4
    assert clk.frame_at(1.2) is None
    assert PlaybackClock(ts, speed=2.0).frame_at(0.52) == 3    # sim t = 1.04 s -> frame 3
    assert PlaybackClock(ts, speed=2.0).frame_at(0.55) == 4    # sim t = 1.10 s lands exactly on frame 4
    assert PlaybackClock(ts, loop=True).frame_at(1.25) == 1   # wraps


def test_clock_subrange_and_video_frames():
    ts = np.arange(0, 1.0, 0.005)                      # 200 Hz, 200 frames
    clk = PlaybackClock(ts, speed=1.0, start=50, end=150)
    assert clk.frame_at(0.0) == 50 and clk.frame_at(0.2) == 90
    frames = clk.frames_for_fps(60)
    assert frames[0] == 50 and frames[-1] <= 149 and frames == sorted(frames)
    with pytest.raises(ValueError):
        PlaybackClock(ts, start=10, end=5)


# ---- validation and analysis -------------------------------------------------
def test_check_trajectory_passes_clean_data_and_flags_bad(row):
    t = row_to_trajectory(row)
    assert all(c.ok is not False for c in check_trajectory(t))
    row["timestamps_s"][10] = row["timestamps_s"][9]               # duplicate timestamp
    bad = check_trajectory(row_to_trajectory(row))
    assert any(c.name == "timestamps strictly increasing" and c.ok is False for c in bad)


def test_finger_activity_summary(row):
    assert finger_of("index4") == "index" and finger_of("thumb3") == "thumb" and finger_of("palm") is None
    s = grasp_summary(row_to_trajectory(make_row()))
    assert s["fingers_ever_used"] == ["thumb", "index"]
    assert s["max_simultaneous_fingers"] == 2 and s["frames_in_contact"] == 20
    assert s["peak_force_n_per_finger"]["index"] == pytest.approx(1.5)
