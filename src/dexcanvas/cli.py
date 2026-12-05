"""Command line entry point:  dexcanvas <command> ...

  probe    measure what the dataset repo and the bucket really support
  info     load one trajectory, print a summary and run data-level checks
  browse   list trajectories in a shard (cheap column read) to pick demos
  replay   replay a trajectory in Genesis (viewer or offscreen mp4)
  official run the dataset authors' Rerun player on the same selectively-fetched files
  clean    delete the temp cache
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import Settings


def _services(s: Settings):
    from .assets import AssetStore
    from .backends import make_backend
    from .cache import TempCache
    from .loader import TrajectoryLoader

    be = make_backend(s)
    cache = TempCache(s.cache_dir / s.source, int(s.max_cache_gb * 1e9), s.ephemeral)
    return be, cache, TrajectoryLoader(be, cache, s), AssetStore(be, cache)


def cmd_probe(s: Settings, a) -> int:
    from .probe import probe_source, verdict

    sources = ["dataset", "bucket"] if a.which == "both" else [a.which]
    reports = [probe_source(s, src, a.shard) for src in sources]
    print(json.dumps(reports, indent=2, default=str))
    print("\n== verdict ==\n" + verdict(reports))
    return 0


def cmd_info(s: Settings, a) -> int:
    from .analysis import grasp_summary
    from .validate import check_contacts_on_mesh, check_trajectory

    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    shape, dist = assets.match_hand_shape(t.mano_shape)
    print(f"{t.trajectory_id}: action={t.action_label} object={t.object_category} frames={t.num_frames} "
          f"({t.duration_s:.2f} s @ {t.frame_rate_hz:.1f} Hz) hand={shape} (beta distance {dist:.4f})")
    print(f"contact point raw fields: {t.contacts.point_fields}")
    for c in check_trajectory(t):
        print(c)
    mesh = assets.object_mesh(t.object_category, max_faces=None)
    print(check_contacts_on_mesh(t, mesh))
    print("grasp summary:", json.dumps(grasp_summary(t), indent=2))
    return 0


def cmd_browse(s: Settings, a) -> int:
    _, _, loader, _ = _services(s)
    n = 0
    for sh in range(a.shard, a.shard + a.count):
        for r in loader.browse_shard(sh):
            if a.object and r["object"] != a.object:
                continue
            if a.action and r["action"] != a.action:
                continue
            print(f"{r['id']}  {r['object']:<18} {str(r['action']):<28} {r['frames']:>5} frames")
            n += 1
            if n >= a.limit:
                return 0
    return 0


def cmd_replay(s: Settings, a) -> int:
    from .replay.genesis_replay import GenesisReplayer, ReplayOptions
    from .validate import check_contacts_on_mesh, check_trajectory

    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    shape, dist = assets.match_hand_shape(t.mano_shape)
    urdf = assets.hand_urdf(shape)
    mesh = assets.object_mesh(t.object_category, max_faces=a.max_faces or None)
    print(f"{t.trajectory_id}: {t.object_category}, {t.num_frames} frames, hand {shape} (d={dist:.4f}), "
          f"cache {assets.cache.size() / 1e6:.0f} MB")

    for c in check_trajectory(t):
        print(c)
    print(check_contacts_on_mesh(t, assets.object_mesh(t.object_category, max_faces=None)))
    if a.dry_run:
        return 0

    opts = ReplayOptions(speed=a.speed, start=a.start, end=a.end, loop=a.loop,
                         show_viewer=not a.no_viewer, cpu=a.cpu,
                         show_contacts=not a.no_contacts, show_keypoints=not a.no_keypoints,
                         force_scale=a.force_scale, record=Path(a.record) if a.record else None, fps=a.fps)
    rep = GenesisReplayer(t, urdf, mesh, opts)
    if a.validate_sim:
        print("\n".join(rep.validate_in_sim()))
    rep.run()
    return 0


def cmd_official(s: Settings, a) -> int:
    from .official import prepare_and_run

    be, cache, loader, assets = _services(s)
    return prepare_and_run(be, cache, loader, assets, a.trajectory_id, a.python,
                           Path(a.save) if a.save else None)


def cmd_clean(s: Settings, a) -> int:
    shutil.rmtree(s.cache_dir, ignore_errors=True)
    print(f"removed {s.cache_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dexcanvas", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["dataset", "bucket"], default="dataset")
    p.add_argument("--revision", help="dataset commit/tag to pin")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--max-cache-gb", type=float, default=4.0)
    p.add_argument("--ephemeral", action="store_true", help="wipe this source's cache on exit")
    p.add_argument("--shard-mode", choices=["auto", "range", "download"], default="auto")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("probe")
    sp.add_argument("--which", choices=["dataset", "bucket", "both"], default="both")
    sp.add_argument("--shard", type=int, default=0)
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("info"); sp.add_argument("trajectory_id"); sp.set_defaults(fn=cmd_info)

    sp = sub.add_parser("browse")
    sp.add_argument("--shard", type=int, default=0)
    sp.add_argument("--count", type=int, default=1, help="number of consecutive shards to scan")
    sp.add_argument("--object"); sp.add_argument("--action")
    sp.add_argument("--limit", type=int, default=40)
    sp.set_defaults(fn=cmd_browse)

    sp = sub.add_parser("replay")
    sp.add_argument("trajectory_id")
    sp.add_argument("--speed", type=float, default=1.0)
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--end", type=int)
    sp.add_argument("--loop", action="store_true")
    sp.add_argument("--no-viewer", action="store_true")
    sp.add_argument("--cpu", action="store_true")
    sp.add_argument("--no-contacts", action="store_true")
    sp.add_argument("--no-keypoints", action="store_true")
    sp.add_argument("--force-scale", type=float, default=0.01, help="arrow metres per newton")
    sp.add_argument("--record", help="write an mp4 (offscreen) instead of opening the viewer")
    sp.add_argument("--fps", type=int, default=60)
    sp.add_argument("--max-faces", type=int, default=50_000, help="decimate object meshes above this; 0 = off")
    sp.add_argument("--validate-sim", action="store_true", help="compare Genesis FK to recorded keypoints")
    sp.add_argument("--dry-run", action="store_true", help="load + data checks only, no Genesis")
    sp.set_defaults(fn=cmd_replay)

    sp = sub.add_parser("official")
    sp.add_argument("trajectory_id")
    sp.add_argument("--python", help="interpreter of a venv with replay/requirements.txt installed")
    sp.add_argument("--save", help="write a .rrd instead of spawning the viewer")
    sp.set_defaults(fn=cmd_official)

    sp = sub.add_parser("clean"); sp.set_defaults(fn=cmd_clean)

    a = p.parse_args(argv)
    kw = dict(source=a.source, revision=a.revision, max_cache_gb=a.max_cache_gb,
              ephemeral=a.ephemeral, shard_mode=a.shard_mode)
    if a.cache_dir:
        kw["cache_dir"] = a.cache_dir
    return a.fn(Settings(**kw), a)


if __name__ == "__main__":
    sys.exit(main())
