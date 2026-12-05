"""Temporary on-disk cache with an LRU size cap.

The cache mirrors the remote layout (``data/``, ``assets/``, ``replay/``), so the
official DexCanvas Rerun player can be pointed straight at it, see ``official.py``.
Files touched in the current session are pinned and never evicted mid-run.
"""

from __future__ import annotations

import atexit
import os
import shutil
from pathlib import Path
from typing import Callable


class TempCache:
    def __init__(self, root: Path, max_bytes: int, ephemeral: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self._pinned: set[Path] = set()
        if ephemeral:
            atexit.register(self.clear)

    # -- paths ---------------------------------------------------------------
    def path(self, rel: str) -> Path:
        """Resolve a cache-relative path, refusing anything that escapes the root.

        ``rel`` can come from a remote manifest, so treat it as untrusted.
        """
        root = self.root.resolve()
        p = (root / rel).resolve()
        if root not in p.parents:
            raise ValueError(f"unsafe cache path: {rel!r}")
        return p

    def has(self, rel: str) -> bool:
        return self.path(rel).is_file()

    # -- reads / writes ------------------------------------------------------
    def ensure(self, rel: str, producer: Callable[[Path], None]) -> Path:
        """Return the cached file, calling ``producer(tmp_path)`` to create it if absent.

        The producer writes to a temporary name; the file only appears under its
        final name if the producer returns normally, so a failed or interrupted
        (or hash-mismatched) download never leaves a corrupt entry.
        """
        p = self.path(rel)
        if p.is_file():
            os.utime(p)
            self._pinned.add(p)
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        try:
            producer(tmp)
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
        self._pinned.add(p)
        self.evict()
        return p

    def put_bytes(self, rel: str, data: bytes) -> Path:
        def write(tmp: Path) -> None:
            tmp.write_bytes(data)

        p = self.path(rel)
        if p.is_file():
            p.unlink()
        return self.ensure(rel, write)

    # -- housekeeping --------------------------------------------------------
    def _files(self) -> list[Path]:
        return [p for p in self.root.rglob("*") if p.is_file() and p.suffix != ".part"]

    def size(self) -> int:
        return sum(p.stat().st_size for p in self._files())

    def evict(self) -> list[Path]:
        """Delete least-recently-used unpinned files until under the size cap."""
        removed: list[Path] = []
        files = sorted(self._files(), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total <= self.max_bytes:
                break
            if p.resolve() in self._pinned:
                continue
            total -= p.stat().st_size
            p.unlink()
            removed.append(p)
        return removed

    def clear(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
