"""Remote storage backends.

Both the dataset repo and the storage bucket expose the same relative layout
(``data/``, ``assets/``, ``replay/``, ...), so a backend is just "a root plus
fsspec-style random-access reads". The Hub's ``HfFileSystem`` handles both
``hf://datasets/<repo>`` and ``hf://buckets/<bucket>`` URIs.

Nothing here assumes that range reads actually work on buckets: ``probe.py``
measures that, and ``loader.py`` falls back to whole-shard download.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .config import Settings


class CountingFile:
    """File-object proxy that counts bytes pulled over the wire (for the probe)."""

    def __init__(self, fh: Any, counter: dict):
        self._fh = fh
        self._counter = counter

    def read(self, *args, **kwargs):
        data = self._fh.read(*args, **kwargs)
        self._counter["bytes"] += len(data)
        return data

    def readinto(self, buf):
        n = self._fh.readinto(buf)
        self._counter["bytes"] += n or 0
        return n

    def __getattr__(self, name):  # seek, tell, close, readable, closed, ...
        return getattr(self._fh, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._fh.close()


class HfFsBackend:
    def __init__(self, kind: str, repo_id: str, token: str | None = None, revision: str | None = None):
        from huggingface_hub import HfFileSystem  # imported lazily: keeps unit tests light

        if kind not in ("dataset", "bucket"):
            raise ValueError(kind)
        self.kind = kind
        self.repo_id = repo_id
        self.name = kind
        self.fs = HfFileSystem(token=token)
        folder = "datasets" if kind == "dataset" else "buckets"
        self.repo_path = f"{folder}/{repo_id}"
        rev = f"@{revision}" if (revision and kind == "dataset") else ""
        self.root = f"hf://{self.repo_path}{rev}"
        self.counter = {"bytes": 0}

    def uri(self, rel: str) -> str:
        return f"{self.root}/{rel.lstrip('/')}"

    def open(self, rel: str):
        return CountingFile(self.fs.open(self.uri(rel), "rb"), self.counter)

    def size(self, rel: str) -> int:
        return int(self.fs.info(self.uri(rel))["size"])

    def ls(self, rel: str = "") -> list[dict]:
        return self.fs.ls(self.uri(rel), detail=True)

    def find(self, rel: str) -> list[str]:
        """Recursive listing, returned as paths relative to the repo root."""
        return [self._to_rel(n) for n in self.fs.find(self.uri(rel))]

    def _to_rel(self, name: str) -> str:
        rest = name.split(self.repo_path, 1)[1]
        if rest.startswith("@"):  # "@revision/path"
            rest = rest.split("/", 1)[1]
        return rest.lstrip("/")

    def download(self, rel: str, dest: Path) -> None:
        """Stream a remote file to ``dest`` (works identically for dataset and bucket)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.open(rel) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)


def make_backend(settings: Settings, source: str | None = None) -> HfFsBackend:
    source = source or settings.source
    if source == "dataset":
        return HfFsBackend("dataset", settings.dataset_repo, settings.token, settings.revision)
    if source == "bucket":
        return HfFsBackend("bucket", settings.bucket_repo, settings.token)
    raise ValueError(source)
