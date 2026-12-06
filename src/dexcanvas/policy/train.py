"""Orchestration: BC from the scripted expert, then PPO fine-tuning, then evaluation.

The object descriptor is computed by the caller (the CLI), so this module never imports
``dexcanvas.ml``: the finger configuration arrives only as a ``FingerConfig``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..grasp.physical import PhysicalParams, Plan
from ..interface import FingerConfig
from . import learn
from .env import MultiEnv, PickDropEnv


def build_env(plan: Plan, urdf: Path, mesh: Path, configs: list[FingerConfig], pp: PhysicalParams,
              obj_desc: np.ndarray, n_envs: int, cpu: bool = False, viewer: bool = False):
    """One Genesis scene per configuration (a scene has a single, fixed hand model)."""
    envs = [PickDropEnv(plan, urdf, mesh, c, pp, obj_desc, n_envs, cpu=cpu, show_viewer=viewer)
            for c in configs]
    return envs[0] if len(envs) == 1 else MultiEnv(envs)


def train(env, configs: list[FingerConfig], out: Path, bc_noise: float = 0.3, bc_rounds: int = 4,
          bc_epochs: int = 200, ppo_iters: int = 100, device: str = "cpu", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    sub = env.envs if isinstance(env, MultiEnv) else [env]
    model = learn.make_actor_critic()

    # 1) demonstrations: scripted plan + noise, successful episodes only
    O, A, rates = [], [], {}
    for e, c in zip(sub, configs):
        o, a, rate = learn.collect_expert(e, c, bc_noise, rng, bc_rounds)
        rates[str(c)] = rate
        if o is not None:
            O.append(o); A.append(a)
    report = {"expert_success_rate": rates, "configs": [str(c) for c in configs]}
    if not O:
        report["error"] = ("scripted expert never succeeded for these configurations; BC/PPO would "
                           "learn nothing. Run `dexcanvas grasp` to check the plan on this object.")
        return report
    obs, act = np.concatenate(O), np.concatenate(A)
    report["bc_samples"] = int(len(obs))
    hist = learn.behaviour_clone(model, obs, act, epochs=bc_epochs, device=device)
    report["bc_final_loss"] = hist[-1]
    report["success_after_bc"] = learn.evaluate(model, env, device)

    # 2) PPO fine-tune (BC regulariser keeps it near the expert)
    if ppo_iters > 0:
        ph = learn.ppo(model, env, iters=ppo_iters, bc_obs=obs, bc_act=act, device=device)
        report["ppo_last_success"] = ph[-1]["success"]
        report["success_after_ppo"] = learn.evaluate(model, env, device)

    out.parent.mkdir(parents=True, exist_ok=True)
    learn.save_policy(model, out, {"configs": [str(c) for c in configs], "report": report})
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return report


def evaluate_saved(env, path: Path, device: str = "cpu") -> float:
    model, _ = learn.load_policy(path)
    return learn.evaluate(model, env, device)
