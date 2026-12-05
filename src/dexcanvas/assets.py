"""Hand URDF bundles and object meshes, fetched on demand and hash-verified.

``assets/manifest.json`` lists every file with size and SHA-256, so each download
is verified before it enters the cache. Files keep their relative layout, so the
URDF's ``meshes/...`` references resolve without any rewriting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .backends import HfFsBackend
from .cache import TempCache

ASSET_MANIFEST_REL = "assets/manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class AssetStore:
    def __init__(self, backend: HfFsBackend, cache: TempCache):
        self.backend, self.cache = backend, cache
        self._manifest: dict | None = None

    def manifest(self) -> dict:
        if self._manifest is None:
            p = self.cache.ensure(ASSET_MANIFEST_REL,
                                  lambda d: self.backend.download(ASSET_MANIFEST_REL, d))
            self._manifest = json.loads(p.read_text())
        return self._manifest

    def _fetch_verified(self, rel: str, sha256: str | None, size: int | None) -> Path:
        def produce(dest: Path) -> None:
            self.backend.download(rel, dest)
            if size is not None and dest.stat().st_size != size:
                raise IOError(f"{rel}: size {dest.stat().st_size} != manifest {size}")
            if sha256 and _sha256(dest) != sha256:
                raise IOError(f"{rel}: SHA-256 mismatch against assets/manifest.json")

        return self.cache.ensure(rel, produce)

    # -- hands ---------------------------------------------------------------
    def match_hand_shape(self, mano_shape: np.ndarray) -> tuple[str, float]:
        """Nearest public hand_shape_XX for a trajectory's MANO beta vector."""
        best, best_d = "", float("inf")
        for h in self.manifest()["hands"]:
            d = float(np.linalg.norm(np.asarray(h["mano_shape"]) - np.asarray(mano_shape)))
            if d < best_d:
                best, best_d = h["shape_id"], d
        return best, best_d

    def hand_urdf(self, shape_id: str) -> Path:
        entry = next(h for h in self.manifest()["hands"] if h["shape_id"] == shape_id)
        urdf: Path | None = None
        for f in entry["files"]:
            p = self._fetch_verified(f"assets/hands/{shape_id}/{f['path']}", f.get("sha256"), f.get("bytes"))
            if f["path"] == "mano_hand.urdf":
                urdf = p
        assert urdf is not None, "mano_hand.urdf missing from manifest entry"
        return urdf

    def hand_joint_names(self, shape_id: str) -> list[str]:
        return next(h for h in self.manifest()["hands"] if h["shape_id"] == shape_id)["joint_names"]

    # -- objects -------------------------------------------------------------
    def object_mesh(self, category: str, max_faces: int | None = 50_000) -> Path:
        """Canonical metre-scale STL. Five categories have ~524k triangles; they are
        decimated (cached) to ``max_faces`` so Genesis stays light on an 8 GB GPU."""
        entry = next(o for o in self.manifest()["objects"] if o["category"] == category)
        src = self._fetch_verified(f"assets/{entry['mesh']}", entry.get("sha256"), entry.get("bytes"))
        if not max_faces or entry["triangles"] <= max_faces:
            return src
        rel = f"assets_decimated/{category}_{max_faces}.stl"
        if self.cache.has(rel):
            return self.cache.ensure(rel, lambda _p: None)

        import trimesh

        def decimate(dest: Path) -> None:
            mesh = trimesh.load(src, force="mesh")
            small = mesh.simplify_quadric_decimation(face_count=max_faces)
            small.export(dest, file_type="stl")

        try:
            return self.cache.ensure(rel, decimate)
        except Exception as exc:  # noqa: BLE001 - e.g. fast-simplification not installed
            print(f"[assets] decimation unavailable ({exc}); using full-resolution {category} mesh")
            return src
