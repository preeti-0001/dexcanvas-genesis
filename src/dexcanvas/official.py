"""Run the dataset authors' own Rerun replay on a minimal, selectively fetched mirror.

``replay/replay_rerun.py`` expects ``--data data --assets assets`` directories. Our
temp cache already mirrors that layout, so we only need to place the pieces for one
trajectory (its shard, the asset bundle it uses, the replay scripts) and run it from
the cache root. This gives an independent reference rendering to compare Genesis against.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .assets import AssetStore
from .backends import HfFsBackend
from .cache import TempCache
from .index import format_id, parse_id
from .loader import TrajectoryLoader


def prepare_and_run(backend: HfFsBackend, cache: TempCache, loader: TrajectoryLoader,
                    assets: AssetStore, trajectory_id: str, python: str | None = None,
                    save: Path | None = None) -> int:
    traj = loader.load(trajectory_id)
    shard_rel, _ = loader.index.locate(trajectory_id)
    cache.ensure(shard_rel, lambda d: backend.download(shard_rel, d))      # whole shard (~100 MB)

    shape_id, _ = assets.match_hand_shape(traj.mano_shape)
    assets.hand_urdf(shape_id)
    assets.object_mesh(traj.object_category, max_faces=None)               # official player wants the original

    for rel in backend.find("replay"):                                     # scripts + requirements.txt
        cache.ensure(rel, lambda d, rel=rel: backend.download(rel, d))

    root = cache.root
    script = root / "replay" / "replay_rerun.py"
    if not script.exists():
        print("replay/replay_rerun.py not found in this source", file=sys.stderr)
        return 2

    cmd = [python or sys.executable, "replay/replay_rerun.py", "--data", "data", "--assets", "assets",
           "--trajectory-id", format_id(parse_id(trajectory_id))]
    cmd += ["--save", str(save)] if save else ["--spawn"]
    print(f"running in {root}:\n  {' '.join(cmd)}\n"
          f"(install its dependencies first: pip install -r {root / 'replay' / 'requirements.txt'}, "
          "preferably in a separate venv passed via --python)")
    return subprocess.call(cmd, cwd=root)
