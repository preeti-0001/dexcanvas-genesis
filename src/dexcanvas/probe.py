"""Measure what each source actually supports, instead of assuming.

For the dataset repo and the bucket this reports: listing, small-file fetch,
SHA-256 agreement of ``assets/manifest.json`` (detects a stale mirror), and the
key question: does a Parquet range read transfer only a fraction of a ~100 MB shard?
"""

from __future__ import annotations

import hashlib
import json
import time

from .backends import make_backend
from .config import Settings


def _timed(fn):
    t0 = time.perf_counter()
    try:
        return fn(), time.perf_counter() - t0, None
    except Exception as exc:  # noqa: BLE001
        return None, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def probe_source(settings: Settings, source: str, shard_no: int = 0) -> dict:
    import pyarrow.parquet as pq

    be = make_backend(settings, source)
    rep: dict = {"source": source, "root": be.root}

    ls, dt, err = _timed(lambda: be.ls(""))
    rep["list_root"] = {"ok": err is None, "seconds": round(dt, 2), "error": err,
                        "entries": [e["name"].rsplit("/", 1)[-1] for e in ls] if ls else None}

    def manifest_hash():
        with be.open("assets/manifest.json") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    h, dt, err = _timed(manifest_hash)
    rep["assets_manifest"] = {"ok": err is None, "seconds": round(dt, 2), "error": err, "sha256": h}

    dm, dt, err = _timed(lambda: json.load(be.open("data/manifest.json")))
    rep["data_manifest"] = {"ok": err is None, "seconds": round(dt, 2), "error": err}
    if dm is None:
        return rep
    shard = dm["shards"][shard_no]["path"]

    size, _, _ = _timed(lambda: be.size(shard))
    rep["shard"] = {"path": shard, "size_mb": round(size / 1e6, 1) if size else None}

    def range_read():
        be.counter["bytes"] = 0
        pf = pq.ParquetFile(be.open(shard))
        meta = pf.metadata
        group_rows = [meta.row_group(g).num_rows for g in range(pf.num_row_groups)]
        row = pf.read_row_group(0).slice(0, 1).to_pylist()[0]
        return {"row_groups": pf.num_row_groups, "rows_per_group": group_rows[:5],
                "bytes_transferred_mb": round(be.counter["bytes"] / 1e6, 2),
                "trajectory_id": row["trajectory_id"], "num_frames": row["num_frames"],
                "contact_point_fields": _point_fields(row)}

    rr, dt, err = _timed(range_read)
    rep["range_read"] = {"ok": err is None, "seconds": round(dt, 2), "error": err, "result": rr}
    if rr and size:
        rr["fraction_of_shard"] = round(rr["bytes_transferred_mb"] / (size / 1e6), 3)
    return rep


def _point_fields(row: dict) -> list[str] | None:
    for frame in row["contacts"]:
        for c in frame or []:
            for p in c.get("points") or []:
                return sorted(p) if isinstance(p, dict) else ["<non-dict point>"]
    return None


def verdict(reports: list[dict]) -> str:
    lines = []
    for r in reports:
        rr = r["range_read"]
        if not rr["ok"]:
            lines.append(f"{r['source']}: range reads FAILED ({rr['error']}) -> use --shard-mode download")
        else:
            frac = rr["result"].get("fraction_of_shard")
            lines.append(f"{r['source']}: range read OK, {rr['result']['bytes_transferred_mb']} MB moved"
                         f"{f' ({frac:.0%} of shard)' if frac is not None else ''} in {rr['seconds']} s")
    hashes = {r["source"]: r["assets_manifest"]["sha256"] for r in reports if r["assets_manifest"]["ok"]}
    if len(hashes) == 2:
        same = len(set(hashes.values())) == 1
        lines.append("assets/manifest.json identical in dataset and bucket" if same else
                     "assets/manifest.json DIFFERS between dataset and bucket (mirror is stale or modified)")
    return "\n".join(lines)
