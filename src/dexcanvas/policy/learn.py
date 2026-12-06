"""Torch side of the manipulation policy: actor-critic, behavioural cloning, PPO.

torch is imported lazily so the rest of the package (and the numpy spec tests) work without it.
NOT executed in the build sandbox (torch unavailable there): treat as untested until you run
``dexcanvas policy bc`` on your machine.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import spec as S


def _torch():
    import torch
    return torch


def make_actor_critic(hidden: int = 256, seed: int | None = None):
    torch = _torch()
    if seed is not None:
        torch.manual_seed(seed)
    nn = torch.nn

    class ActorCritic(nn.Module):
        """Mean action in [-1,1] (tanh), state-independent log-std, scalar value. The action
        mask is derived from the finger mask inside the observation, so removed DoFs always
        output exactly 0 whatever the weights are."""

        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(S.OBS_DIM, hidden), nn.ELU(), nn.Linear(hidden, hidden),
                                    nn.ELU(), nn.Linear(hidden, S.N_DOF))
            self.v = nn.Sequential(nn.Linear(S.OBS_DIM, hidden), nn.ELU(), nn.Linear(hidden, hidden),
                                   nn.ELU(), nn.Linear(hidden, 1))
            self.log_std = nn.Parameter(torch.full((S.N_DOF,), -1.5))
            owner = torch.as_tensor(S.DOF_FINGER)
            self.register_buffer("owner", owner)

        def act_mask(self, obs):
            m5 = obs[:, S.MASK_SLICE]                                    # [N,5]
            idx = self.owner.clamp(min=0)
            m = m5[:, idx]                                               # [N,28]
            return torch.where(self.owner[None, :] < 0, torch.ones_like(m), m)

        def mean(self, obs):
            return torch.tanh(self.pi(obs)) * self.act_mask(obs)

        def value(self, obs):
            return self.v(obs).squeeze(-1)

        def dist(self, obs):
            std = self.log_std.exp().expand(obs.shape[0], -1)
            return torch.distributions.Normal(self.mean(obs), std), self.act_mask(obs)

        def log_prob(self, obs, act):
            d, m = self.dist(obs)
            return (d.log_prob(act) * m).sum(-1)                         # masked DoFs contribute 0

        def entropy(self, obs):
            d, m = self.dist(obs)
            return (d.entropy() * m).sum(-1)

    return ActorCritic()


# ---------------------------------------------------------------------------------------------
def collect_expert(env, config, noise: float, rng: np.random.Generator, rounds: int,
                   max_episodes: int | None = None):
    """Roll the scripted plan (as actions) with Gaussian action noise; keep ONLY successful
    episodes. Observations are the ones the learner will see, so noise-induced recoveries
    are not available (plain BC; DAgger would relabel) -- documented limitation."""
    exp, clip = S.expert_actions(env.ep, config)
    if clip > 0.02:
        print(f"[bc] warning: {clip:.1%} of expert actions clipped; raise spec.SCALE")
    O, A, kept_eps, tot = [], [], 0, 0
    for _ in range(rounds):
        obs = env.reset()
        o_ep, a_ep = [], []
        for h in range(env.ep.horizon):
            a = exp[h][None, :] + noise * rng.standard_normal((env.n, S.N_DOF)).astype(np.float32)
            a *= S.act_mask_from_finger_mask(config.mask())
            o_ep.append(obs); a_ep.append(np.clip(a, -1, 1))
            obs, _, done, info = env.step(a)
        ok = np.asarray(info["success"], bool)
        tot += len(ok)
        if max_episodes is not None:                                  # matched demo budget across arms
            ok = ok & (np.cumsum(ok) + kept_eps <= max_episodes)
        kept_eps += int(ok.sum())
        if ok.any():
            O.append(np.stack(o_ep, 1)[ok].reshape(-1, S.OBS_DIM))      # [n_ok*H, obs]
            A.append(np.stack(a_ep, 1)[ok].reshape(-1, S.N_DOF))
        if max_episodes is not None and kept_eps >= max_episodes:
            break
    if not O:
        return None, None, 0.0
    return np.concatenate(O), np.concatenate(A), kept_eps / max(tot, 1)


def behaviour_clone(model, obs: np.ndarray, act: np.ndarray, epochs: int = 200, batch: int = 4096,
                    lr: float = 1e-3, device: str = "cpu") -> list[float]:
    torch = _torch()
    model.to(device)
    X = torch.as_tensor(obs, device=device); Y = torch.as_tensor(act, device=device)
    opt = torch.optim.Adam(list(model.pi.parameters()), lr=lr)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=device); tot = 0.0
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = ((model.mean(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
        hist.append(tot / len(X))
    return hist


def ppo(model, env, iters: int = 100, epochs: int = 5, minibatch: int = 4096, clip: float = 0.2,
        lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95, ent_coef: float = 0.0,
        bc_obs: np.ndarray | None = None, bc_act: np.ndarray | None = None, bc_coef: float = 0.1,
        device: str = "cpu", log=print) -> list[dict]:
    """PPO, one fixed-horizon rollout per iteration across all envs. ``bc_*`` adds a small
    behaviour-cloning regulariser so fine-tuning cannot drift far from the expert early on."""
    torch = _torch()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for it in range(iters):
        obs = env.reset()
        O, A, LP, R, V = [], [], [], [], []
        with torch.no_grad():
            for _ in range(env.ep.horizon):
                o = torch.as_tensor(obs, device=device)
                d, m = model.dist(o)
                a = (d.sample() * m).clamp(-1, 1)
                O.append(o); A.append(a)
                LP.append((d.log_prob(a) * m).sum(-1)); V.append(model.value(o))
                obs, r, done, info = env.step(a.cpu().numpy())
                R.append(torch.as_tensor(r, device=device))
        rew = torch.stack(R).cpu().numpy(); val = torch.stack(V).cpu().numpy()
        adv, ret = S.gae(rew, val, np.zeros(env.n, np.float32), gamma, lam)
        Ot, At = torch.cat(O), torch.cat(A); LPt = torch.cat(LP)
        ADV = torch.as_tensor(adv.reshape(-1), device=device); RET = torch.as_tensor(ret.reshape(-1), device=device)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        if bc_obs is not None:
            BX = torch.as_tensor(bc_obs, device=device); BY = torch.as_tensor(bc_act, device=device)
        for _ in range(epochs):
            perm = torch.randperm(len(Ot), device=device)
            for i in range(0, len(Ot), minibatch):
                b = perm[i:i + minibatch]
                lp = model.log_prob(Ot[b], At[b])
                ratio = (lp - LPt[b]).exp()
                pl = -torch.min(ratio * ADV[b], ratio.clamp(1 - clip, 1 + clip) * ADV[b]).mean()
                vl = ((model.value(Ot[b]) - RET[b]) ** 2).mean()
                loss = pl + 0.5 * vl - ent_coef * model.entropy(Ot[b]).mean()
                if bc_obs is not None and bc_coef > 0:
                    j = torch.randint(0, len(BX), (min(minibatch, len(BX)),), device=device)
                    loss = loss + bc_coef * ((model.mean(BX[j]) - BY[j]) ** 2).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        succ = float(np.mean(info["success"]))
        extra = {k: float(np.mean(v)) for k, v in info.items() if k != "success"}
        hist.append({"iter": it, "env_steps": (it + 1) * env.n * env.ep.horizon,
                     "mean_reward": float(rew.sum(0).mean()), "success": succ, **extra})
        log(f"[ppo] it {it:4d}  return {hist[-1]['mean_reward']:7.2f}  success {succ:.2f}")
    return hist


def evaluate_full(model, env, device: str = "cpu", episodes: int = 1) -> dict:
    """Deterministic policy over ``episodes`` batched rollouts (start positions are jittered, so
    environments differ). Returns means plus the per-episode success vector."""
    torch = _torch()
    model.to(device).eval()
    acc: dict[str, list] = {}
    with torch.no_grad():
        for _ in range(episodes):
            obs = env.reset()
            for _ in range(env.ep.horizon):
                a = model.mean(torch.as_tensor(obs, device=device)).cpu().numpy()
                obs, _, done, info = env.step(a)
            for k, v in info.items():
                acc.setdefault(k, []).append(np.asarray(v, dtype=float))
    cat = {k: np.concatenate(v) for k, v in acc.items()}
    out = {k: float(np.mean(v)) for k, v in cat.items()}
    out["n_episodes"] = int(len(cat["success"]))
    out["success_vector"] = cat["success"].tolist()
    return out


def evaluate(model, env, device: str = "cpu", episodes: int = 1) -> float:
    return evaluate_full(model, env, device, episodes)["success"]


def save_policy(model, path: Path, meta: dict) -> None:
    _torch().save({"state": model.state_dict(), "meta": meta}, path)


def load_policy(path: Path):
    ck = _torch().load(path, map_location="cpu")
    m = make_actor_critic()
    m.load_state_dict(ck["state"])
    return m, ck["meta"]
