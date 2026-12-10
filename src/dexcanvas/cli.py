"""Command line entry point:  dexcanvas <command> ...

  probe    measure what the dataset repo and the bucket really support
  info     load one trajectory, print a summary and run data-level checks
  browse   list trajectories in a shard (cheap column read) to pick demos
  replay   replay a trajectory in Genesis (viewer or offscreen mp4)
  grasp    minimum-finger analysis (importance -> geometry -> Genesis pick-and-drop)
  ml       build | train | predict : learned finger-subset selector (scikit-learn / XGBoost)
  policy   train | eval : finger-conditioned BC + PPO manipulation policy (needs torch)
  experiment  the five MinFinger experiments (importance, ML, feasibility, policy, efficiency)
  official run the dataset authors' Rerun player on the same selectively-fetched files
  clean    delete the temp cache
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import Settings


def _services(s: Settings):
    from .assets import AssetStore
    from .backends import make_backend
    from .cache import TempCache
    from .loader import TrajectoryLoader

    be = make_backend(s)
    cache = TempCache(s.cache_dir / s.source, int(s.max_cache_gb * 1e9), s.ephemeral)
    return be, cache, TrajectoryLoader(be, cache, s), AssetStore(be, cache)


def cmd_probe(s: Settings, a) -> int:
    from .probe import probe_source, verdict

    sources = ["dataset", "bucket"] if a.which == "both" else [a.which]
    reports = [probe_source(s, src, a.shard) for src in sources]
    print(json.dumps(reports, indent=2, default=str))
    print("\n== verdict ==\n" + verdict(reports))
    return 0


def cmd_info(s: Settings, a) -> int:
    from .analysis import grasp_summary
    from .validate import check_contacts_on_mesh, check_trajectory

    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    shape, dist = assets.match_hand_shape(t.mano_shape)
    print(f"{t.trajectory_id}: action={t.action_label} object={t.object_category} frames={t.num_frames} "
          f"({t.duration_s:.2f} s @ {t.frame_rate_hz:.1f} Hz) hand={shape} (beta distance {dist:.4f})")
    print(f"contact point raw fields: {t.contacts.point_fields}")
    for c in check_trajectory(t):
        print(c)
    mesh = assets.object_mesh(t.object_category, max_faces=None)
    print(check_contacts_on_mesh(t, mesh))
    print("grasp summary:", json.dumps(grasp_summary(t), indent=2))
    return 0


def cmd_browse(s: Settings, a) -> int:
    _, _, loader, _ = _services(s)
    n = 0
    for sh in range(a.shard, a.shard + a.count):
        for r in loader.browse_shard(sh):
            if a.object and r["object"] != a.object:
                continue
            if a.action and r["action"] != a.action:
                continue
            print(f"{r['id']}  {r['object']:<18} {str(r['action']):<28} {r['frames']:>5} frames")
            n += 1
            if n >= a.limit:
                return 0
    return 0


def cmd_replay(s: Settings, a) -> int:
    from .replay.genesis_replay import GenesisReplayer, ReplayOptions
    from .validate import check_contacts_on_mesh, check_trajectory

    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    shape, dist = assets.match_hand_shape(t.mano_shape)
    urdf = assets.hand_urdf(shape)
    mesh = assets.object_mesh(t.object_category, max_faces=a.max_faces or None)
    print(f"{t.trajectory_id}: {t.object_category}, {t.num_frames} frames, hand {shape} (d={dist:.4f}), "
          f"cache {assets.cache.size() / 1e6:.0f} MB")

    for c in check_trajectory(t):
        print(c)
    print(check_contacts_on_mesh(t, assets.object_mesh(t.object_category, max_faces=None)))
    if a.dry_run:
        return 0

    opts = ReplayOptions(speed=a.speed, start=a.start, end=a.end, loop=a.loop,
                         show_viewer=not a.no_viewer, cpu=a.cpu,
                         show_contacts=not a.no_contacts, show_keypoints=not a.no_keypoints,
                         force_scale=a.force_scale, record=Path(a.record) if a.record else None, fps=a.fps)
    rep = GenesisReplayer(t, urdf, mesh, opts)
    if a.validate_sim:
        print("\n".join(rep.validate_in_sim()))
    rep.run()
    return 0


def cmd_grasp(s: Settings, a) -> int:
    """Minimum-finger analysis: importance -> geometry -> (optional) Genesis pick-and-drop."""
    from .grasp.geometry_eval import GeoThresholds
    from .grasp.physical import PhysicalParams, build_plan, run_in_genesis
    from .grasp.select import report, select_minimum_fingers

    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    pp = PhysicalParams(lift_m=a.lift, transport_m=a.transport, friction=a.friction)
    thr = GeoThresholds(coverage=a.min_coverage, opposition=a.min_opposition,
                        force_balance=a.min_force_balance, torque_balance=a.min_torque_balance,
                        persistence=a.min_persistence)
    print(f"{t.trajectory_id}: {t.object_category}, {t.num_frames} frames")

    runner = None
    if not a.geometry_only:
        shape, _ = assets.match_hand_shape(t.mano_shape)
        urdf = assets.hand_urdf(shape)
        mesh = assets.object_mesh(t.object_category, max_faces=a.max_faces or None)
        plan = build_plan(t, pp)
        work = s.cache_dir / "grasp_work"
        print(f"plan: grasp frame {plan.grasp_frame}, {len(plan.phase)} sim steps per run")

        def runner(fingers, removed):
            print(f"  physical run: keep {'+'.join(fingers)}", flush=True)
            return run_in_genesis(t, plan, urdf, mesh, fingers, removed, work, pp,
                                  show_viewer=a.viewer, cpu=a.cpu)

    sel = select_minimum_fingers(t, runner, pp, thr, max_runs=a.max_runs, run_control=not a.no_control)
    print(report(sel))
    return 0


def _obj_points(assets, t, n=2048):
    from .ml.features import sample_surface_points
    return sample_surface_points(assets.object_mesh(t.object_category, max_faces=20_000), n)


def cmd_ml(s: Settings, a) -> int:
    from .interface import all_subsets
    from .ml import dataset as D
    from .ml import train as T

    if a.ml_cmd == "build":
        from .grasp.geometry_eval import GeoThresholds
        from .grasp.physical import PhysicalParams, build_plan, run_in_genesis

        _, _, loader, assets = _services(s)
        pp, thr = PhysicalParams(), GeoThresholds()
        out = D.rows_path(Path(a.out), a.subsets)          # one row file per subset mode
        done = D.existing_keys(out)                         # (traj, fingers) already stored
        done_trajs = {k[0] for k in done}
        vocab = a.action_vocab.split(",") if a.action_vocab else []
        print(f"[ml build] subsets={a.subsets} -> {out} ({len(done)} rows already there)")
        for n in range(1, a.last_trajectory_id + 1):
            tid = f"traj_{n:08d}"
            if a.subsets == "all" and all((tid, "+".join(c)) in done for c in all_subsets()):
                print(f"{tid}: all 31 rows already in {out}, skipped")
                continue
            t = loader.load(tid)
            runner = None
            if not a.geometry_only:
                shape, _ = assets.match_hand_shape(t.mano_shape)
                urdf, plan = assets.hand_urdf(shape), build_plan(t, pp)
                mesh = assets.object_mesh(t.object_category, max_faces=20_000)
                work = s.cache_dir / "grasp_work"

                def runner(fingers, removed, t=t, plan=plan, urdf=urdf, mesh=mesh):
                    return run_in_genesis(t, plan, urdf, mesh, fingers, removed, work, pp, cpu=a.cpu)
            try:
                rows = D.build_trajectory_dataset(t, runner, _obj_points(assets, t), pp, thr, vocab,
                                                  physical_budget=a.physical_budget,
                                                  subset_mode=a.subsets, skip=done)
            except ValueError as exc:                       # e.g. no finger contacts at all
                print(f"{tid}: skipped ({exc})")
                continue
            if not rows:
                print(f"{tid}: all rows already in {out}, skipped")
                continue
            D.save_rows(rows, out)
            done.update(D.row_key(r) for r in rows)
            n_ok = sum(r["feasible"] == 1 for r in rows)
            new = "partly new" if tid in done_trajs else "new"
            print(f"{tid}: {len(rows)} {new} rows, {n_ok} feasible -> {out}")
        return 0

    if a.ml_cmd == "train":
        rows = D.load_rows(Path(a.data))
        vocab = a.action_vocab.split(",") if a.action_vocab else []   # must equal the one used in `ml build`
        rep = T.cross_validate(rows, a.feature_set, a.backend)
        print(json.dumps(rep, indent=2, default=str))
        if "error" not in rep:
            T.fit_and_save(rows, Path(a.out), a.feature_set, a.backend, vocab, metrics=rep)
            print(f"saved {a.out}")
        return 0

    from .ml.dataset import needs_demo
    from .ml.infer import format_prediction, load_bundle, predict       # predict
    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    bundle = load_bundle(Path(a.model))
    pred = predict(bundle, _obj_points(assets, t), action_label=t.action_label,
                   trajectory=t if needs_demo(bundle["feature_set"]) else None)
    print(format_prediction(pred))
    return 0


def cmd_policy(s: Settings, a) -> int:
    from .grasp.physical import PhysicalParams, build_plan
    from .interface import FingerConfig
    from .policy import spec as PS
    from .policy import train as PT

    _, _, loader, assets = _services(s)
    t = loader.load(a.trajectory_id)
    pp = PhysicalParams()

    if a.fingers:
        configs = [FingerConfig.parse(f) for f in a.fingers]
    else:                                                    # take the selector's output
        from .ml.dataset import needs_demo
        from .ml.infer import load_bundle, predict
        bundle = load_bundle(Path(a.model))
        pred = predict(bundle, _obj_points(assets, t), action_label=t.action_label,
                       trajectory=t if needs_demo(bundle["feature_set"]) else None)
        configs = [pred.config]
        print(f"selector chose {pred.config} (P={pred.probability:.2f}{', FALLBACK' if pred.fallback else ''})")

    from .ml.features import object_features                # descriptor only; the policy never sees ml/
    mesh = assets.object_mesh(t.object_category, max_faces=20_000)
    desc = PS.descriptor(object_features(_obj_points(assets, t)))
    shape, _ = assets.match_hand_shape(t.mano_shape)
    plan = build_plan(t, pp)
    env = PT.build_env(plan, assets.hand_urdf(shape), mesh, configs, pp, desc, a.n_envs, a.cpu, a.viewer)

    if a.policy_cmd == "train":
        rep = PT.train(env, configs, Path(a.out), a.bc_noise, a.bc_rounds, a.bc_epochs, a.ppo_iters,
                       device=a.device)
    else:
        rep = {"success_rate": PT.evaluate_saved(env, Path(a.policy), a.device)}
    print(json.dumps(rep, indent=2, default=str))
    return 1 if "error" in rep else 0


def cmd_experiment(s: Settings, a) -> int:
    """Run one of the five MinFinger experiments; results go to <out>/exp<N>_*/ ."""
    from .experiments import common as EC
    from .experiments import sources as ES
    from .grasp.geometry_eval import GeoThresholds
    from .grasp.physical import PhysicalParams

    pp, thr = PhysicalParams(), GeoThresholds()
    root = Path(a.out)
    ids = ES.read_ids(a.ids, a.ids_file)
    vocab = a.action_vocab.split(",") if a.action_vocab else []
    _, _, loader, assets = _services(s)
    need_physics = a.exp in (3, 4) or (a.exp == 2 and not a.geometry_only)
    src = ES.DexCanvasSource(loader, assets, s.cache_dir / "grasp_work", pp, physics=need_physics and a.exp != 4,
                             cpu=a.cpu)
    items = list(src.items(ids))
    print(f"{len(items)} trajectories, {len({i.group for i in items})} object categories")

    if a.exp == 1:
        from .experiments import exp1_importance as E
        res = E.run(items, EC.Out(root / "exp1_importance", vars(a)), thr, a.seed)
    elif a.exp == 2:
        from .experiments import exp2_ml as E
        from .experiments.external import NpzSource
        ext = {n: list(NpzSource(Path(p), n).items()) for n, p in (x.split("=", 1) for x in a.external or [])}
        res = E.run(items, EC.Out(root / "exp2_ml", vars(a)), ext, thr, pp, vocab, a.physical_budget,
                    tuple(a.backend), None, a.test_frac, a.splits, a.seed)
    elif a.exp == 3:
        from .experiments import exp3_feasibility as E
        res = E.run(items, EC.Out(root / "exp3_feasibility", vars(a)), thr, pp, a.audit_frac, a.physical_budget, a.seed)
    elif a.exp == 4:
        from .experiments import exp4_policy as E
        from .interface import FingerConfig
        from .ml.features import object_features
        from .policy import spec as PS
        from .policy import train as PT
        it = items[0]
        arms = {n: FingerConfig.parse(f) for n, f in (x.split("=", 1) for x in a.arm)}
        desc = PS.descriptor(object_features(it.points))
        plan = build_plan(it.traj, pp)
        cfg = E.TrainCfg(n_envs=a.n_envs, n_demo_episodes=a.demos, ppo_iters=a.ppo_iters,
                         seeds=tuple(range(a.seeds)), device=a.device, margin=a.margin)

        def factory(conf):
            return PT.build_env(plan, it.urdf, it.mesh, [conf], pp, desc, a.n_envs, a.cpu)
        res = E.run(factory, arms, EC.Out(root / "exp4_policy", vars(a)), cfg, reference=a.reference)
    else:
        import json
        from .experiments import exp5_efficiency as E
        res = E.run(json.loads(Path(a.exp4_summary).read_text()), EC.Out(root / "exp5_efficiency", vars(a)), a.margin)
    print(json.dumps(res, indent=2, default=str)[:4000])
    return 0


def cmd_official(s: Settings, a) -> int:
    from .official import prepare_and_run

    be, cache, loader, assets = _services(s)
    return prepare_and_run(be, cache, loader, assets, a.trajectory_id, a.python,
                           Path(a.save) if a.save else None)


def cmd_clean(s: Settings, a) -> int:
    shutil.rmtree(s.cache_dir, ignore_errors=True)
    print(f"removed {s.cache_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dexcanvas", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["dataset", "bucket"], default="dataset")
    p.add_argument("--revision", help="dataset commit/tag to pin")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--max-cache-gb", type=float, default=4.0)
    p.add_argument("--ephemeral", action="store_true", help="wipe this source's cache on exit")
    p.add_argument("--shard-mode", choices=["auto", "range", "download"], default="auto")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("probe")
    sp.add_argument("--which", choices=["dataset", "bucket", "both"], default="both")
    sp.add_argument("--shard", type=int, default=0)
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("info"); sp.add_argument("trajectory_id"); sp.set_defaults(fn=cmd_info)

    sp = sub.add_parser("browse")
    sp.add_argument("--shard", type=int, default=0)
    sp.add_argument("--count", type=int, default=1, help="number of consecutive shards to scan")
    sp.add_argument("--object"); sp.add_argument("--action")
    sp.add_argument("--limit", type=int, default=40)
    sp.set_defaults(fn=cmd_browse)

    sp = sub.add_parser("replay")
    sp.add_argument("trajectory_id")
    sp.add_argument("--speed", type=float, default=1.0)
    sp.add_argument("--start", type=int, default=0)
    sp.add_argument("--end", type=int)
    sp.add_argument("--loop", action="store_true")
    sp.add_argument("--no-viewer", action="store_true")
    sp.add_argument("--cpu", action="store_true")
    sp.add_argument("--no-contacts", action="store_true")
    sp.add_argument("--no-keypoints", action="store_true")
    sp.add_argument("--force-scale", type=float, default=0.01, help="arrow metres per newton")
    sp.add_argument("--record", help="write an mp4 (offscreen) instead of opening the viewer")
    sp.add_argument("--fps", type=int, default=60)
    sp.add_argument("--max-faces", type=int, default=50_000, help="decimate object meshes above this; 0 = off")
    sp.add_argument("--validate-sim", action="store_true", help="compare Genesis FK to recorded keypoints")
    sp.add_argument("--dry-run", action="store_true", help="load + data checks only, no Genesis")
    sp.set_defaults(fn=cmd_replay)

    sp = sub.add_parser("grasp", help="minimum-finger analysis")
    sp.add_argument("trajectory_id")
    sp.add_argument("--geometry-only", action="store_true", help="stages 1-2 only, no Genesis")
    sp.add_argument("--max-runs", type=int, default=12, help="cap on physical runs")
    sp.add_argument("--no-control", action="store_true", help="skip the all-fingers control run")
    sp.add_argument("--viewer", action="store_true"); sp.add_argument("--cpu", action="store_true")
    sp.add_argument("--max-faces", type=int, default=20_000, help="object mesh face cap for physics")
    sp.add_argument("--lift", type=float, default=0.10, help="lift height, m")
    sp.add_argument("--transport", type=float, default=0.15, help="transport distance along +x, m")
    sp.add_argument("--friction", type=float, default=1.0)
    sp.add_argument("--min-coverage", type=float, default=0.4)
    sp.add_argument("--min-opposition", type=float, default=0.5)
    sp.add_argument("--min-force-balance", type=float, default=0.5)
    sp.add_argument("--min-torque-balance", type=float, default=0.5)
    sp.add_argument("--min-persistence", type=float, default=0.8)
    sp.set_defaults(fn=cmd_grasp)

    sp = sub.add_parser("ml", help="learned finger-subset selector")
    ms = sp.add_subparsers(dest="ml_cmd", required=True)
    b = ms.add_parser("build", help="label finger subsets of trajectories -> JSONL (one file per --subsets mode)")
    b.add_argument("--last_trajectory_id", type=int, choices=range(1, 111857), default=10, metavar="N",
                   help="build traj_00000001 .. traj_N (inclusive), 1..111856"); b.add_argument("--out", default="ml_rows.jsonl")
    b.add_argument("--geometry-only", action="store_true"); b.add_argument("--cpu", action="store_true")
    b.add_argument("--physical-budget", type=int, default=8)
    b.add_argument("--subsets", choices=["existing", "all"], default="existing",
                   help="existing: only subsets of the fingers that touch the object in the trajectory; "
                        "all: all 31 finger subsets. Rows go to <out>_existing.jsonl / <out>_all31.jsonl; "
                        "rows already in that file (same trajectory + fingers) are not rebuilt")
    b.add_argument("--action-vocab", help="comma list of action labels, e.g. pinch,power")
    tr = ms.add_parser("train", help="grouped CV report + fit")
    tr.add_argument("--data", required=True); tr.add_argument("--out", default="finger_selector.joblib")
    tr.add_argument("--feature-set", choices=["base", "contact", "contact_only", "base_no_task", "base_no_object", "subset_only", "contact_no_loc"], default="base")
    tr.add_argument("--backend", choices=["rf", "xgb"], default="rf")
    tr.add_argument("--action-vocab")
    pr = ms.add_parser("predict"); pr.add_argument("trajectory_id"); pr.add_argument("--model", required=True)
    sp.set_defaults(fn=cmd_ml)

    sp = sub.add_parser("policy", help="finger-conditioned BC + PPO policy")
    ps = sp.add_subparsers(dest="policy_cmd", required=True)
    for name in ("train", "eval"):
        q = ps.add_parser(name); q.add_argument("trajectory_id")
        q.add_argument("--fingers", action="append", help="e.g. thumb+index (repeat for several); "
                       "omit to use the ML selector via --model")
        q.add_argument("--model", help="finger_selector.joblib (used when --fingers is omitted)")
        q.add_argument("--n-envs", type=int, default=32); q.add_argument("--cpu", action="store_true")
        q.add_argument("--viewer", action="store_true"); q.add_argument("--device", default="cuda")
        if name == "train":
            q.add_argument("--out", default="policy.pt"); q.add_argument("--bc-noise", type=float, default=0.3)
            q.add_argument("--bc-rounds", type=int, default=4); q.add_argument("--bc-epochs", type=int, default=200)
            q.add_argument("--ppo-iters", type=int, default=100)
        else:
            q.add_argument("--policy", required=True)
    sp.set_defaults(fn=cmd_policy)

    sp = sub.add_parser("experiment", help="run MinFinger experiment 1-5")
    sp.add_argument("exp", type=int, choices=[1, 2, 3, 4, 5])
    sp.add_argument("ids", nargs="*"); sp.add_argument("--ids-file")
    sp.add_argument("--out", default="results"); sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--cpu", action="store_true")
    sp.add_argument("--action-vocab"); sp.add_argument("--physical-budget", type=int, default=8)
    sp.add_argument("--geometry-only", action="store_true", help="exp 2: label by geometry only")
    sp.add_argument("--backend", nargs="+", default=["rf"]); sp.add_argument("--test-frac", type=float, default=0.25)
    sp.add_argument("--splits", type=int, default=5)
    sp.add_argument("--external", nargs="*", help="NAME=FOLDER of adapted .npz sequences (see experiments/external.py)")
    sp.add_argument("--audit-frac", type=float, default=0.25, help="exp 3: share of geometry-failing subsets run in physics")
    sp.add_argument("--arm", action="append", default=[], help="exp 4: NAME=fingers, e.g. full=thumb+index+middle+ring+pinky")
    sp.add_argument("--reference", default="full"); sp.add_argument("--seeds", type=int, default=3)
    sp.add_argument("--n-envs", type=int, default=32); sp.add_argument("--demos", type=int, default=32)
    sp.add_argument("--ppo-iters", type=int, default=100); sp.add_argument("--device", default="cuda")
    sp.add_argument("--margin", type=float, default=0.10)
    sp.add_argument("--exp4-summary", help="exp 5: path to exp4_policy/summary.json")
    sp.set_defaults(fn=cmd_experiment)

    sp = sub.add_parser("official")
    sp.add_argument("trajectory_id")
    sp.add_argument("--python", help="interpreter of a venv with replay/requirements.txt installed")
    sp.add_argument("--save", help="write a .rrd instead of spawning the viewer")
    sp.set_defaults(fn=cmd_official)

    sp = sub.add_parser("clean"); sp.set_defaults(fn=cmd_clean)

    a = p.parse_args(argv)
    kw = dict(source=a.source, revision=a.revision, max_cache_gb=a.max_cache_gb,
              ephemeral=a.ephemeral, shard_mode=a.shard_mode)
    if a.cache_dir:
        kw["cache_dir"] = a.cache_dir
    return a.fn(Settings(**kw), a)


if __name__ == "__main__":
    sys.exit(main())
