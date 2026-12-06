"""Experiment 5 - finger-reduction efficiency.

Reads the experiment-4 summary (any number of arms, e.g. 5, 3, 2 fingers) and adds the static
cost of each configuration. Does a reduced hand reach comparable success with fewer active DoF,
less actuator work, smoother control and faster learning?

Static (from the configuration):  actuated finger DoF, total active DoF, policy action dimension
that carries signal. Dynamic (from experiment 4): finger actuator work (PD torque x velocity,
summed over finger joints, J), action jerk, environment steps to the success threshold, training
wall time, BC demonstrations needed. "Comparable" is decided by the non-inferiority test of
experiment 4, never by eyeballing means.

The network has the same size for every arm (fixed 28-DoF layout), so the number of policy
parameters is NOT a saving here; only the controlled hardware and the measured effort are.
"""

from __future__ import annotations

from ..interface import FingerConfig
from .common import Out


def _ratio(a, b):
    return None if a is None or b in (None, 0) else a / b


def run(summary4: dict, out: Out, margin: float | None = None) -> dict:
    arms = summary4["arms"]
    ref = summary4["reference_arm"]
    if ref not in arms:
        raise ValueError("reference arm missing from experiment 4 results")
    rows = []
    for name, a in arms.items():
        conf = FingerConfig.parse(a["config"])
        r = arms[ref]
        row = {"arm": name, "fingers": len(conf), "finger_dof": a["finger_dof"], "active_dof": a["active_dof"],
               "success": a["final_success"]["mean"], "pose_err_m": a["final_pose_err_m"]["mean"],
               "contact_frac": a["final_contact_frac"]["mean"],
               "effort_j": a["final_effort_j"]["mean"], "act_jerk": a["final_act_jerk"]["mean"],
               "steps_to_threshold": a["steps_to_threshold"]["mean_steps"],
               "reached_in_seeds": a["steps_to_threshold"]["reached_in_seeds"],
               "curve_auc": a["curve_auc"]["mean"], "train_seconds": a["train_seconds_mean"]}
        for k in ("finger_dof", "active_dof", "effort_j", "act_jerk", "steps_to_threshold", "train_seconds"):
            row[f"{k}_vs_ref"] = _ratio(row[k], {"finger_dof": r["finger_dof"], "active_dof": r["active_dof"],
                                                   "effort_j": r["final_effort_j"]["mean"],
                                                   "act_jerk": r["final_act_jerk"]["mean"],
                                                   "steps_to_threshold": r["steps_to_threshold"]["mean_steps"],
                                                   "train_seconds": r["train_seconds_mean"]}[k])
        v = summary4["vs_reference"].get(name)
        row["success_non_inferior"] = None if v is None else v["non_inferior_success"]
        rows.append(row)
    out.csv("efficiency_table.csv", rows)

    verdict = []
    for row in rows:
        if row["arm"] == ref:
            continue
        ok = row["success_non_inferior"]
        saves = [k for k in ("finger_dof", "active_dof", "effort_j", "act_jerk") if (row[f"{k}_vs_ref"] or 1) < 1]
        verdict.append({"arm": row["arm"], "success_non_inferior": ok, "reduced_cost_on": saves,
                        "statement": ("comparable success demonstrated within the margin" if ok else
                                      "comparable success NOT demonstrated" if ok is False else "not computable")})
    res = {"reference": ref, "margin": margin or summary4["margin"], "table": rows, "verdict": verdict}
    out.json("summary.json", res)
    _plot(rows, out)
    out.manifest()
    return res


def _plot(rows, out: Out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(rows, key=lambda r: r["fingers"])
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    x = [r["fingers"] for r in rows]
    for ax, k, t in zip(axs, ("success", "effort_j", "act_jerk"), ("success", "finger actuator work (J)", "action jerk")):
        ax.plot(x, [r[k] for r in rows], marker="o"); ax.set(xlabel="fingers kept", title=t)
    out.fig("efficiency.png", fig)
