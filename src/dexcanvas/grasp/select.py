"""Stage 4: pick the fewest-finger configuration that passes geometry AND physics.

1. rank fingers by importance (stage 1)
2. enumerate subsets smallest first (stage 2) and keep those passing the geometric thresholds
3. run the physical task (stage 3) on candidates in order, stop at the first success
4. report a control run with all fingers: if the control fails, the physical setup (gains,
   friction, contact model) is not trustworthy and no reduced result should be believed

The physical runner is injected, so the search logic is testable without Genesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..model import FINGERS, Trajectory
from .geometry_eval import GeoThresholds, GeometricMetrics, GeometryContext, generate_configs
from .importance import FingerImportance, ImportanceParams, compute_importance
from .physical import PhysicalParams, PhysicalResult, build_plan


@dataclass
class Candidate:
    fingers: tuple[str, ...]
    geometry: GeometricMetrics
    geometry_pass: bool
    physical: PhysicalResult | None = None
    physical_pass: bool | None = None


@dataclass
class Selection:
    importance: FingerImportance
    candidates: list[Candidate]
    control: Candidate | None
    selected: Candidate | None
    skipped_geometry: int = 0
    runs: int = 0
    warnings: list[str] = field(default_factory=list)


PhysicalRunner = Callable[[tuple[str, ...], tuple[str, ...]], PhysicalResult]


def select_minimum_fingers(t: Trajectory, runner: PhysicalRunner | None,
                           pp: PhysicalParams | None = None, thr: GeoThresholds | None = None,
                           ip: ImportanceParams | None = None, max_runs: int = 12,
                           run_control: bool = True) -> Selection:
    pp, thr = pp or PhysicalParams(), thr or GeoThresholds()
    imp = compute_importance(t, ip)
    ctx = GeometryContext(t)
    all_f = tuple(f for f in FINGERS if f in imp.fingers)

    sel = Selection(importance=imp, candidates=[], control=None, selected=None)
    geo = {c: ctx.evaluate(c) for c in generate_configs(imp)}

    def physical(fingers: tuple[str, ...]) -> PhysicalResult:
        removed = tuple(f for f in FINGERS if f not in fingers)   # removes every finger not kept
        sel.runs += 1
        return runner(fingers, removed)

    if runner is not None and run_control:
        full = Candidate(all_f, geo[all_f], geo[all_f].passes(thr))
        full.physical = physical(all_f)
        full.physical_pass = full.physical.success(pp)
        sel.control = full
        if not full.physical_pass:
            sel.warnings.append("CONTROL (all fingers) FAILED the physical task: tune gains/friction "
                                "before trusting any reduced-finger result.")

    for fingers, m in geo.items():
        cand = Candidate(fingers, m, m.passes(thr))
        sel.candidates.append(cand)
        if not cand.geometry_pass:
            sel.skipped_geometry += 1
            continue
        if runner is None or sel.selected is not None or sel.runs >= max_runs:
            continue
        if sel.control is not None and fingers == all_f:
            cand.physical, cand.physical_pass = sel.control.physical, sel.control.physical_pass
        else:
            cand.physical = physical(fingers)
            cand.physical_pass = cand.physical.success(pp)
        if cand.physical_pass:
            sel.selected = cand

    if runner is None:
        passing = [c for c in sel.candidates if c.geometry_pass]
        sel.warnings.append("geometry only (no physical run): smallest geometric pass is "
                            f"{passing[0].fingers if passing else None}")
    elif sel.selected is None and sel.runs >= max_runs:
        sel.warnings.append(f"stopped after max_runs={max_runs} physical runs without a success")
    return sel


def report(sel: Selection) -> str:
    L = ["== finger importance ==", sel.importance.table(),
         f"removal order (most expendable first): {sel.importance.removal_order}", "",
         "== configurations (smallest first) ==",
         "fingers                      cov   opp   force torque persist | geo  physical"]
    for c in sel.candidates:
        m = c.geometry
        phys = "-" if c.physical_pass is None else ("PASS" if c.physical_pass else "FAIL")
        L.append(f"{'+'.join(c.fingers):<28} {m.coverage:.2f}  {m.opposition:.2f}  {m.force_balance:.2f}  "
                 f"{m.torque_balance:.2f}   {m.persistence:.2f}   | {'ok ' if c.geometry_pass else 'no '}  {phys}")
        if c.physical:
            r = c.physical
            L.append(f"    contact {r.contact_stability:.2f}  slip {r.slip_m * 1e3:.1f} mm / {r.slip_rad:.2f} rad  "
                     f"lift {r.lift_success}  dropped {r.drop_success}  placed {r.placed} (err {r.place_error_m * 1e3:.1f} mm)")
    L.append("")
    if sel.control is not None:
        L.append(f"control (all fingers): {'PASS' if sel.control.physical_pass else 'FAIL'}")
    L += [f"WARNING: {w}" for w in sel.warnings]
    L.append(f"SELECTED: {'+'.join(sel.selected.fingers) if sel.selected else 'none'}  "
             f"({sel.runs} physical runs, {sel.skipped_geometry} configs rejected by geometry)")
    return "\n".join(L)
