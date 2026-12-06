"""Experiment 4 - policy learning: full-finger vs reduced-finger demonstration.

Arms are finger configurations (e.g. ``full=thumb+index+middle+ring+pinky``, ``reduced=thumb+index``).
Every arm sees IDENTICAL conditions: same object, same recorded demonstration (the scripted plan
is the recorded DexCanvas targets; a reduced arm drops the removed fingers' columns), same seeds,
same number of successful BC demonstration episodes, same network, same BC epochs, same PPO
iterations / batch / learning rate, same reward form, same start-position jitter and evaluation
protocol. Per seed: BC -> evaluate -> PPO (logging every iteration) -> evaluate.

Metrics: success rate, final object position error, object orientation error, contact stability
(fraction of steps with >= 2 fingers touching), finger actuator work, action jerk, environment
steps to reach a success threshold, area under the learning curve, and BC-only success vs number
of demonstrations (sample efficiency). Needs torch + Genesis; ``compare`` is pure numpy.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..interface import FingerConfig
from .common import Out, bootstrap_ci, non_inferior, paired_bootstrap

METRICS = ("success", "pose_err_m", "rot_err_rad", "contact_frac", "effort_j", "act_jerk")


@dataclass
class TrainCfg:
    n_envs: int = 32
    n_demo_episodes: int = 32
    bc_noise: float = 0.3
    bc_rounds: int = 8
    bc_epochs: int = 200
    ppo_iters: int = 100
    eval_episodes: int = 4                    # batched rollouts; total = n_envs * eval_episodes
    success_threshold: float = 0.8
    demo_sweep: tuple[int, ...] = (2, 4, 8, 16, 32)
    seeds: tuple[int, ...] = (0, 1, 2)
    device: str = "cpu"
    margin: float = 0.10                      # non-inferiority margin on success rate (absolute)


def run_arm(env, spec_config: FingerConfig, cfg: TrainCfg, seed: int) -> dict:
    """One arm, one seed. ``env`` is a PickDropEnv built for ``spec_config``."""
    import torch
    from ..policy import learn
    from ..policy import spec as S

    torch.manual_seed(seed)
    env.rng = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 12345)
    t0 = time.time()
    model = learn.make_actor_critic(seed=seed)
    obs, act, rate = learn.collect_expert(env, spec_config, cfg.bc_noise, rng, cfg.bc_rounds, cfg.n_demo_episodes)
    out = {"config": str(spec_config), "seed": seed, "active_dof": int(len(env.kept)),
           "finger_dof": int(len(env.finger_cols)), "demo_keep_rate": rate}
    if obs is None:
        out["error"] = "scripted expert never succeeded; nothing to imitate"
        return out
    H = env.ep.horizon
    out["n_demo_episodes"] = int(len(obs) // H)
    hist = learn.behaviour_clone(model, obs, act, epochs=cfg.bc_epochs, device=cfg.device)
    out["bc_final_loss"] = hist[-1]
    out["after_bc"] = learn.evaluate_full(model, env, cfg.device, cfg.eval_episodes)
    out["ppo"] = learn.ppo(model, env, iters=cfg.ppo_iters, bc_obs=obs, bc_act=act,
                           device=cfg.device, log=lambda *_: None)
    out["final"] = learn.evaluate_full(model, env, cfg.device, cfg.eval_episodes)
    out["train_seconds"] = time.time() - t0
    out["env_steps_per_iter"] = env.n * H

    sweep = {}
    for n in cfg.demo_sweep:                                  # sample efficiency of BC alone
        if n * H > len(obs):
            continue
        m = learn.make_actor_critic(seed=seed)
        learn.behaviour_clone(m, obs[:n * H], act[:n * H], epochs=cfg.bc_epochs, device=cfg.device)
        sweep[n] = learn.evaluate_full(m, env, cfg.device, cfg.eval_episodes)["success"]
    out["bc_demo_sweep"] = sweep
    return out


def run(env_factory: Callable[[FingerConfig], object], arms: dict[str, FingerConfig], out: Out,
        cfg: TrainCfg | None = None, arm_runner=run_arm, reference: str | None = None) -> dict:
    cfg = cfg or TrainCfg()
    results = []
    for name, conf in arms.items():
        env = env_factory(conf)
        for seed in cfg.seeds:
            r = arm_runner(env, conf, cfg, seed)
            r["arm"] = name
            results.append(r)
            out.json("raw_results.json", results)             # incremental
    summary = compare(results, cfg, reference or next(iter(arms)))
    out.json("summary.json", summary)
    out.csv("per_seed.csv", _flat(results))
    out.csv("learning_curves.csv", _curves(results))
    _plots(results, summary, cfg, out)
    out.manifest({"arms": {k: str(v) for k, v in arms.items()}, "cfg": cfg.__dict__})
    return summary


# ---------------------------------------------------------------------------------------------
def _flat(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        row = {"arm": r["arm"], "seed": r["seed"], "config": r.get("config"), "active_dof": r.get("active_dof"),
               "error": r.get("error")}
        for k in METRICS:
            row[f"final_{k}"] = (r.get("final") or {}).get(k)
            row[f"after_bc_{k}"] = (r.get("after_bc") or {}).get(k)
        row.update(steps_to_threshold=r.get("steps_to_threshold"), curve_auc=r.get("curve_auc"),
                   train_seconds=r.get("train_seconds"))
        rows.append(row)
    return rows


def _curves(results: list[dict]) -> list[dict]:
    return [{"arm": r["arm"], "seed": r["seed"], **h} for r in results for h in r.get("ppo", [])]


def curve_stats(r: dict, thr: float) -> tuple[float | None, float | None]:
    """(env steps until success first reaches thr, mean success over the PPO curve)."""
    h = r.get("ppo") or []
    if not h:
        return None, None
    s = np.array([x["success"] for x in h])
    steps = [x["env_steps"] for x in h]
    hit = np.flatnonzero(s >= thr)
    return (float(steps[hit[0]]) if len(hit) else None), float(s.mean())


def compare(results: list[dict], cfg: TrainCfg, reference: str) -> dict:
    good = [r for r in results if "error" not in r]
    for r in good:
        r["steps_to_threshold"], r["curve_auc"] = curve_stats(r, cfg.success_threshold)
    arms = sorted({r["arm"] for r in results}, key=lambda a: [r["arm"] for r in results].index(a))
    out: dict = {"reference_arm": reference, "n_seeds": len(cfg.seeds), "margin": cfg.margin,
                 "threshold": cfg.success_threshold, "arms": {},
                 "failed": [{"arm": r["arm"], "seed": r["seed"], "error": r["error"]} for r in results if "error" in r]}
    for a in arms:
        rs = [r for r in good if r["arm"] == a]
        if not rs:
            continue
        d = {"config": rs[0]["config"], "active_dof": rs[0]["active_dof"], "finger_dof": rs[0]["finger_dof"],
             "n_seeds": len(rs)}
        for k in METRICS:
            for phase in ("after_bc", "final"):
                m, lo, hi = bootstrap_ci([r[phase][k] for r in rs])
                d[f"{phase}_{k}"] = {"mean": m, "ci95": [lo, hi]}
        reached = [r["steps_to_threshold"] for r in rs if r["steps_to_threshold"] is not None]
        d["steps_to_threshold"] = {"reached_in_seeds": len(reached), "mean_steps": float(np.mean(reached)) if reached else None}
        d["curve_auc"] = dict(zip(("mean", "lo", "hi"), bootstrap_ci([r["curve_auc"] for r in rs])))
        d["train_seconds_mean"] = float(np.mean([r["train_seconds"] for r in rs]))
        sweep = {}
        for n in cfg.demo_sweep:
            v = [r["bc_demo_sweep"][n] for r in rs if n in r.get("bc_demo_sweep", {})]
            if v:
                sweep[n] = float(np.mean(v))
        d["bc_success_by_n_demos"] = sweep
        out["arms"][a] = d

    ref = {r["seed"]: r for r in good if r["arm"] == reference}
    out["vs_reference"] = {}
    for a in arms:
        if a == reference:
            continue
        mine = {r["seed"]: r for r in good if r["arm"] == a}
        seeds = sorted(set(ref) & set(mine))
        if not seeds:
            continue
        cmp = {}
        for k in METRICS:
            cmp[k] = paired_bootstrap([ref[s]["final"][k] for s in seeds], [mine[s]["final"][k] for s in seeds])
        cmp["curve_auc"] = paired_bootstrap([ref[s]["curve_auc"] for s in seeds], [mine[s]["curve_auc"] for s in seeds])
        both = [s for s in seeds if ref[s]["steps_to_threshold"] and mine[s]["steps_to_threshold"]]
        cmp["steps_to_threshold"] = (paired_bootstrap([ref[s]["steps_to_threshold"] for s in both],
                                                      [mine[s]["steps_to_threshold"] for s in both])
                                     if both else {"note": "threshold not reached by both arms in any common seed"})
        cmp["non_inferior_success"] = non_inferior(cmp["success"], cfg.margin)
        cmp["note"] = ("non-inferior = lower 95% CI bound of (arm - reference) success exceeds "
                       f"-{cfg.margin}. With {len(seeds)} paired seeds the interval is wide; "
                       "None means it could not be computed.")
        out["vs_reference"][a] = cmp
    return out


def _plots(results, summary, cfg, out: Out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = list(summary["arms"])
    if not arms:
        return
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    for a in arms:
        rs = [r for r in results if r["arm"] == a and r.get("ppo")]
        if not rs:
            continue
        n = min(len(r["ppo"]) for r in rs)
        x = np.array([h["env_steps"] for h in rs[0]["ppo"][:n]])
        for ax, key in zip(axs[:2], ("success", "pose_err_m")):
            Y = np.array([[h[key] for h in r["ppo"][:n]] for r in rs])
            ax.plot(x, Y.mean(0), label=a); ax.fill_between(x, Y.min(0), Y.max(0), alpha=0.2)
        sw = summary["arms"][a]["bc_success_by_n_demos"]
        if sw:
            axs[2].plot(list(sw), list(sw.values()), marker="o", label=a)
    axs[0].axhline(cfg.success_threshold, ls=":", c="gray")
    axs[0].set(xlabel="environment steps", ylabel="success", title="PPO learning curve (min-max over seeds)")
    axs[1].set(xlabel="environment steps", ylabel="object position error (m)", title="Placement error")
    axs[2].set(xlabel="BC demonstration episodes", ylabel="success (BC only)", title="Demonstration efficiency")
    axs[0].legend(fontsize=7)
    out.fig("learning_curves.png", fig)
