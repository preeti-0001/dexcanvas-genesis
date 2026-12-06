"""Shared pieces: data-source contract, output directory, seeds, bootstrap statistics."""

from __future__ import annotations

import csv
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol

import numpy as np

from ..grasp.physical import PhysicalResult
from ..model import Trajectory

Runner = Callable[[tuple, tuple], PhysicalResult]          # (kept fingers, removed fingers)


@dataclass
class Item:
    """One trajectory plus what the experiments need around it."""
    traj: Trajectory
    points: np.ndarray                                   # object surface samples, object frame, m
    mesh: Path | None = None                             # needed for Genesis only
    urdf: Path | None = None                             # hand URDF, needed for Genesis only
    dataset: str = "dexcanvas"
    runner: Runner | None = None                         # physical pick-and-drop for this item
    meta: dict = field(default_factory=dict)

    @property
    def group(self) -> str:
        return self.traj.object_category


class Source(Protocol):
    name: str

    def items(self, ids: Iterable[str] | None = None) -> Iterator[Item]: ...


class Out:
    """Output directory with small writers; also records what produced the numbers."""

    def __init__(self, path: Path, params: dict | None = None):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.params = params or {}

    def json(self, name: str, obj) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(obj, indent=2, default=_jsonable))
        return p

    def csv(self, name: str, rows: list[dict]) -> Path:
        p = self.dir / name
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        return p

    def fig(self, name: str, fig) -> Path:
        p = self.dir / name
        fig.savefig(p, dpi=150, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
        return p

    def manifest(self, extra: dict | None = None) -> None:
        import sys
        vers = {}
        for m in ("numpy", "scipy", "sklearn", "torch", "genesis", "xgboost"):
            try:
                vers[m] = __import__(m).__version__
            except Exception:  # noqa: BLE001
                vers[m] = None
        self.json("manifest.json", {"params": self.params, "python": sys.version.split()[0],
                                    "platform": platform.platform(), "versions": vers,
                                    "seconds": round(time.time() - self.t0, 1), **(extra or {})})


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def split_by_object(items: list[Item], test_frac: float, seed: int) -> tuple[list[Item], list[Item]]:
    """Hold out whole object categories (never trajectories of a category on both sides)."""
    groups = sorted({i.group for i in items})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(test_frac * len(groups))))
    test = set(groups[:n_test])
    return [i for i in items if i.group not in test], [i for i in items if i.group in test]


def bootstrap_ci(x, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile CI. With very few samples the interval is wide; report n alongside."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Paired difference b - a (e.g. reduced - full, matched by seed)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    m, lo, hi = bootstrap_ci(d, n_boot, alpha, seed)
    return {"n_pairs": int(len(d)), "mean_diff": m, "ci_low": lo, "ci_high": hi}


def non_inferior(diff: dict, margin: float) -> bool | None:
    """True if the CI lower bound of (reduced - full) exceeds -margin. None if undefined."""
    lo = diff["ci_low"]
    return None if lo != lo else bool(lo > -margin)
