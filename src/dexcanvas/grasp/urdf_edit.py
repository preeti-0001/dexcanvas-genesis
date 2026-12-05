"""Disable fingers by deleting them from the URDF.

Removing the finger's joint chain and every link below it deletes the collision geometry
and the DoFs outright, which is a cleaner "disabled finger" than a parked joint: it cannot
touch the object or be pushed by it. The edited URDF is written next to the original so the
relative ``meshes/...`` references still resolve.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

from ..model import HAND_DOF_NAMES


def remove_fingers(urdf: Path, fingers: Iterable[str], out: Path) -> tuple[Path, list[str]]:
    """Write ``out`` without the given fingers; return (out, remaining DoF names in recorded order)."""
    fingers = list(fingers)
    tree = ET.parse(urdf)
    root = tree.getroot()
    joints = root.findall("joint")
    links = {l.get("name"): l for l in root.findall("link")}

    children: dict[str, list[ET.Element]] = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)

    removed_j: set[str] = set()
    removed_l: set[str] = set()

    def visit(j: ET.Element) -> None:
        removed_j.add(j.get("name"))
        child = j.find("child").get("link")
        removed_l.add(child)
        for g in children.get(child, []):
            visit(g)

    for f in fingers:
        pat = re.compile(rf"^j\d_{f}_")
        seeds = [j for j in joints if pat.match(j.get("name", ""))]
        if not seeds:
            raise ValueError(f"no joints named like 'j<n>_{f}_*' in {urdf.name}; cannot remove {f}")
        for j in seeds:
            visit(j)

    for j in joints:
        if j.get("name") in removed_j:
            root.remove(j)
    for name in removed_l:
        if name in links:
            root.remove(links[name])

    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out, encoding="utf-8", xml_declaration=True)
    remaining = [n for n in HAND_DOF_NAMES if n not in removed_j]
    return out, remaining
