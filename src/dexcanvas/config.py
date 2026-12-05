"""Runtime settings. One object, passed around explicitly (no globals)."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DATASET_REPO = "Dex-GEM/DexCanvas"
BUCKET_REPO = "preeti-dudi/DexCanvas-bucket"


def _default_cache_dir() -> Path:
    env = os.environ.get("DEXCANVAS_CACHE")
    return Path(env) if env else Path(tempfile.gettempdir()) / "dexcanvas_cache"


@dataclass
class Settings:
    # "dataset" = canonical Dex-GEM repo (read-only, versioned)
    # "bucket"  = your mutable mirror / scratch space
    source: str = "dataset"
    dataset_repo: str = DATASET_REPO
    bucket_repo: str = BUCKET_REPO
    revision: str | None = None  # dataset only: pin a commit or tag for reproducibility

    cache_dir: Path = field(default_factory=_default_cache_dir)
    max_cache_gb: float = 4.0
    ephemeral: bool = False  # wipe this source's cache at interpreter exit

    # How to read a Parquet shard:
    #   "range"    -> HTTP range reads through HfFileSystem (footer + one row group)
    #   "download" -> fetch the whole ~100 MB shard into the temp cache
    #   "auto"     -> try "range", fall back to "download" on any failure
    shard_mode: str = "auto"

    token: str | None = field(default_factory=lambda: os.environ.get("HF_TOKEN"))

    def __post_init__(self) -> None:
        if self.source not in ("dataset", "bucket"):
            raise ValueError(f"source must be 'dataset' or 'bucket', got {self.source!r}")
        if self.shard_mode not in ("auto", "range", "download"):
            raise ValueError(f"bad shard_mode {self.shard_mode!r}")
        self.cache_dir = Path(self.cache_dir)
