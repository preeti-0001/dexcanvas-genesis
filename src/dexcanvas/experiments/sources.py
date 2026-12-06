"""Real data sources: DexCanvas via the streaming loader (only the requested trajectories and
their assets are fetched), plus the Genesis runner for each item."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from ..grasp.physical import PhysicalParams, build_plan, run_in_genesis
from .common import Item


class DexCanvasSource:
    name = "dexcanvas"

    def __init__(self, loader, assets, work_dir: Path, pp: PhysicalParams, physics: bool = True,
                 cpu: bool = False, max_faces: int = 20_000, n_points: int = 2048):
        self.loader, self.assets, self.work, self.pp = loader, assets, work_dir, pp
        self.physics, self.cpu, self.max_faces, self.n = physics, cpu, max_faces, n_points

    def items(self, ids: Iterable[str] | None = None) -> Iterator[Item]:
        from ..ml.features import sample_surface_points
        for tid in ids or []:
            t = self.loader.load(tid)
            mesh = self.assets.object_mesh(t.object_category, max_faces=self.max_faces)
            shape, _ = self.assets.match_hand_shape(t.mano_shape)
            urdf = self.assets.hand_urdf(shape)
            runner = None
            if self.physics:
                plan = build_plan(t, self.pp)

                def runner(fingers, removed, t=t, plan=plan, urdf=urdf, mesh=mesh):
                    return run_in_genesis(t, plan, urdf, mesh, fingers, removed, self.work, self.pp, cpu=self.cpu)
            yield Item(t, sample_surface_points(mesh, self.n), mesh, urdf, "dexcanvas", runner)


def read_ids(ids: list[str] | None, ids_file: str | None) -> list[str]:
    out = list(ids or [])
    if ids_file:
        out += [l.strip() for l in Path(ids_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    if not out:
        raise SystemExit("give trajectory ids (positional) or --ids-file")
    return list(dict.fromkeys(out))
