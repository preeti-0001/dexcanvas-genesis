# dexcanvas-genesis

Stream, inspect, validate and replay individual DexCanvas trajectories in Genesis **without
downloading the 958 GB release**. One trajectory costs a Parquet footer + one row group (or one
~100 MB shard as fallback) plus a few hundred KB of hand/object assets, held in a size-capped
temp cache.

## 1. Dataset vs. bucket (what was verified)

| | `Dex-GEM/DexCanvas` (dataset) | `preeti-dudi/DexCanvas-bucket` (bucket) |
|---|---|---|
| Layout | `data/`, `assets/`, `images/`, `metadata/`, `replay/`, docs | **identical**, 22,292 files, 958 GB |
| Nature | canonical, git/Xet-versioned, ODbL, `revision=` pinning | mutable S3-like store, no versions, no PRs |
| Read API | `hf://datasets/...` via `HfFileSystem`, `hf_hub_download`, `datasets` streaming | `hf://buckets/...` via `HfFileSystem`, `download_bucket_files`, `list_bucket_tree` (huggingface_hub >= 1.5) |
| Freshness | upstream is still being updated | snapshot, last updated 1 day before this was written |

- `datasets.load_dataset(streaming=True)` iterates rows **sequentially**; reaching `traj_00090000`
  means scanning past ~700 shards. Direct shard access using `data/manifest.json` is O(1), so
  that is what the loader does (for both sources).
- Bucket has no `datasets` integration, no `revision`, and can drift from upstream (`probe`
  compares `assets/manifest.json` hashes).
- **Not verified from here:** whether range reads on bucket Parquet really move only a fraction
  of a shard, and relative speed. `dexcanvas probe` measures both on your machine; the loader
  falls back to whole-shard download automatically if range reads fail.

**Recommendation:** default to the dataset repo (canonical, free, pinnable). Use the bucket for
things that are *yours and mutable*: derived contact analyses, decimated meshes, a trajectory
index, results of future experiments. Switch the read path with `--source bucket` only if `probe`
shows it is faster for you. Keeping a 958 GB private mirror may incur storage charges, so check
hf.co/storage pricing for your plan.

Ignore `DEXROBOT/DexCanvas` and `DEXROBOT/DexCanvas-v2`: older/other releases with different
layouts.

## 2. Architecture

```
cli.py ──► loader.py ──► backends.py ──► HfFileSystem (hf://datasets/… | hf://buckets/…)
  │           │  index.py   (manifest: id -> shard,row)        ▲ HTTP range reads
  │           └► cache.py  (temp LRU cache, mirrors remote layout, atomic + path-safe)
  │  assets.py  (manifest-driven, SHA-256-verified hand URDF bundle + object STL, decimation)
  │  validate.py / analysis.py   (numpy-only checks; finger activity for grasp research)
  └► replay/genesis_replay.py     (Genesis scene, overlays, timestamp clock, mp4 recording)
     official.py                   (runs the authors' Rerun player on the same cache = reference)
```

`model.py` holds plain numpy dataclasses (`Trajectory`, CSR-style `Contacts`); everything
downstream (Genesis, analysis, future retargeting) consumes only those.

## 3. Install (Windows 11 + WSL2, Ubuntu 24.04)

```bash
# Windows side: current NVIDIA driver (do NOT install a Linux driver in WSL). Check:
nvidia-smi

sudo apt update && sudo apt install -y python3-venv python3-dev build-essential mesa-utils
python3 -m venv ~/venvs/dex && source ~/venvs/dex/bin/activate
pip install -U pip

# PyTorch first, command from pytorch.org matching your driver, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu128

cd dexcanvas-genesis
pip install -e ".[genesis,dev]"          # numpy scipy pyarrow huggingface_hub trimesh genesis-world pytest
python -c "import genesis as gs; gs.init(backend=gs.gpu); print('genesis ok')"

# Hugging Face auth (token needs read access to your bucket if it is private)
hf auth login                            # or: export HF_TOKEN=hf_xxx
```

WSL2 rendering hints (from the Genesis install docs): check `glxinfo -B` shows NVIDIA;
`export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`; for offscreen `export PYOPENGL_PLATFORM=egl`;
last resort `export LIBGL_ALWAYS_SOFTWARE=1`. If the viewer is black or fails, use `--record out.mp4`.

## 4. First replay, step by step

```bash
pytest -q                                              # 18 offline tests, no network needed

dexcanvas probe                                        # 1. what does each source support?
dexcanvas browse --shard 0 --limit 20                  # 2. pick a demo (cheap column read)
dexcanvas info traj_00000001                           # 3. schema, contact fields, data checks
dexcanvas replay traj_00000001 --dry-run               # 4. load + assets + checks, no Genesis
dexcanvas replay traj_00000001 --validate-sim --no-viewer   # 5. Genesis FK vs recorded keypoints
dexcanvas replay traj_00000001                         # 6. interactive viewer
dexcanvas replay traj_00000001 --record out.mp4 --speed 0.25   # 7. slow-motion video
dexcanvas official traj_00000001                       # 8. authors' replay as reference
dexcanvas clean                                        # wipe the temp cache
```

Useful flags: `--source bucket`, `--revision <commit>`, `--shard-mode download`,
`--max-cache-gb`, `--ephemeral`, `--start/--end` (frame range), `--loop`, `--force-scale`
(arrow metres per newton), `--no-contacts`, `--no-keypoints`, `--max-faces 0` (full-res meshes).

Overlays: skin-colour hand (URDF FK from `urdf_dof`), yellow object, **blue spheres = recorded
21 keypoints** (compare with the URDF hand), **red spheres = contact points**, **orange arrows =
`total_force_world_n`** per contacting link.

## 5. Validation checklist

`info`/`replay` print PASS/WARN/INFO lines. What each one proves:

1. **Timestamps** strictly increasing; playback uses `timestamps_s`, never an assumed rate (the
   paper mentions 120 Hz capture, the release is ~200 Hz).
2. **`urdf_dof[:3]` vs `global_position_world_m`**: a constant offset means the URDF root is not
   the wrist origin (INFO, not a failure).
3. **Contact points on the object surface** after mapping world -> object frame with the object
   pose. Median distance of a few mm confirms the world frame, the rotvec convention and the mesh
   origin all at once. Centimetres means one of them is wrong.
4. **`--validate-sim`**: Genesis link positions vs recorded keypoints, palm vs wrist, object
   pose round-trip through Genesis (quaternion order is wxyz there).
5. Eyeball against `dexcanvas official` for the same ID.

## 6. Extending

- **Contact analysis / minimum-finger grasps:** `analysis.finger_activity` gives [T,5] finger
  activity and force; add subset search / force-closure on top. Write derived results to the
  bucket (`batch_bucket_files`), not to the dataset.
- **Cross-embodiment:** add an embodiment descriptor (URDF, DoF names, keypoint/link map) and a
  retargeting module that consumes `Trajectory` + `Contacts` (contact-anchored, object frame, as
  in the paper §5.5). `GenesisReplayer` takes any URDF plus a DoF-name list, so a robot-hand
  replay is a new `HAND_DOF_NAMES` source, not a rewrite.
- **Physics replay:** flip `collision=False`/gravity in `genesis_replay.build()` and drive
  `urdf_dof_target` with `control_dofs_position` instead of `set_dofs_position`.
- **Browsing at scale:** build a small `id -> (object, action, frames)` index file once and keep
  it in the bucket.

## 7. Known unverified points

Written without access to your machine, Genesis, pyarrow or the network from the build sandbox:

- The `points[]` field names inside a contact are not documented. The loader discovers the
  position key (prefers a name containing `world`) and raises an error listing the fields if
  none matches; `probe`/`info` print the real field names.
- Genesis calls (`gs.morphs.URDF(fixed=True, collision=False)`, `set_dofs_position`,
  `get_links_pos`, `draw_debug_*`, camera recording) follow the current Genesis docs but were not
  executed. Debug overlays may not appear in `--record` videos; if so use the viewer.
- Whether the URDF joint limits/axes match `urdf_dof` exactly is what `--validate-sim` tests.
- The `official` command assumes `replay_rerun.py` is run from a root containing `data/` and
  `assets/`, as the dataset card shows; its own `requirements.txt` should live in a separate venv.

## 8. Minimum-finger analysis (`dexcanvas grasp`)

```bash
dexcanvas grasp traj_00000001 --geometry-only      # stages 1-2, no Genesis, seconds
dexcanvas grasp traj_00000001                      # + control run and Genesis pick-and-drop
dexcanvas grasp traj_00000001 --max-runs 6 --lift 0.08 --transport 0.12 --friction 1.2
```

Pipeline (`src/dexcanvas/grasp/`):

1. **`importance.py`**: per finger that touches the object, four criteria from the recorded contacts:
   *area* (contact-point count, the only area information the release provides), *spatial
   uniqueness* (share of its points, in the object frame, farther than 1.5 cm from every other
   contact), *temporal persistence* (share of contact frames it is active), *temporal overlap*
   (how many other fingers are active while it is). Importance = mean of area, uniqueness,
   persistence and (1 - overlap). The lowest score is removed first.
2. **`geometry_eval.py`**: every subset of the touching fingers, smallest first (ties: most
   important fingers first), scored by coverage, opposition, force-balance proxy, torque-balance
   proxy and temporal persistence; a configuration must meet all five thresholds
   (`--min-coverage` etc., defaults 0.4 / 0.5 / 0.5 / 0.5 / 0.8). Palm contacts are never removed.
3. **`physical.py` + `urdf_edit.py`**: removed fingers are deleted from the URDF (joint chain and
   links), then approach -> close -> lift -> hold -> transport -> place -> release -> settle runs in
   Genesis with gravity and a ground plane at the object's start height. Measured: contact
   stability (share of carry steps with >= 2 fingers touching), slip (object drift in the hand
   frame), lift success, drop, and placement error.
4. **`select.py`**: tries geometry-passing configurations in order and keeps the first that passes
   the physical task, so the answer is the fewest fingers that pass both. A **control run with all
   fingers** goes first: if it fails, the report says so, because then the physical setup (gains,
   friction, contact query), not the grasp, is what failed.

Limits to keep in mind:

- All thresholds, weights and the 1.5 cm radius are defaults to tune, not values from the paper.
- The torque proxy is taken about the object-frame origin, which is the mesh origin, not
  necessarily the centre of mass. Force direction signs follow `total_force_world_n` as recorded.
- Palm contacts count for stability but not as fingers. A grasp that depends on the palm will show
  as needing "zero" fingers' worth of opposition: check the palm contribution by hand.
- PD gains in `PhysicalParams` are untuned guesses, and the Genesis calls (contact query, friction
  material, URDF edit loading) were **not executed** here. The offline tests cover the planner,
  scoring, URDF edit and selection logic; the first Genesis run is the real test.
- The pick-and-drop moves the wrist rigidly from the grasp pose. It does not re-plan the grasp,
  so a small gains problem can look like a grasp failure; compare against the control run.

## 9. ML finger selector + finger-conditioned manipulation policy

Two **separate** models. The only thing they share is `dexcanvas.interface.FingerConfig`;
`dexcanvas/policy/` never imports `dexcanvas/ml/`.

```
object geometry + task --> [ml: RandomForest/XGBoost] --> FingerConfig --> [policy: BC + PPO] --> actions
        (which fingers?)                                      (how to use them?)
```

### 9.1 Selector (`dexcanvas/ml/`)

```bash
# 1. label finger subsets till trajectory id 1118 (geometry metrics + Genesis pick-and-drop)
dexcanvas ml build --last_trajectory_id 11187 --out rows.jsonl --subsets existing --action-vocab pinch,power
#    --subsets all       all 31 subsets               -> rows_all31.jsonl
#    --subsets existing  only subsets of the fingers that touch the object in that trajectory
#                        (2^k - 1 for k touching fingers) -> rows_existing.jsonl
#    rows already in the target file (same trajectory + fingers) are not rebuilt, so an
#    interrupted or extended run (bigger --last_trajectory_id) only adds what is missing
#    add --geometry-only to skip Genesis (labels then come from geometry alone)
# 2. grouped cross-validation report, then fit and save
dexcanvas ml train --data rows_existing.jsonl --out finger_selector.joblib --feature-set base --action-vocab pinch,power
# 3. new object -> smallest predicted-feasible subset
dexcanvas ml predict traj_00000099 --model finger_selector.joblib
```

- **Features:** object (PCA box extents/ratios, hull volume/area, sphericity/linearity/planarity,
  radial histogram; rotation-invariant, from sampled surface points), task (lift, transport,
  friction, action label) and subset (which fingers). A `contact` feature set adds contact area,
  uniqueness, persistence, force distribution and the geometric metrics.
- **`base` vs `contact`:** contact features need a demonstration of the object, which a genuinely
  new object does not have. `base` is the deployable model; `contact` only works when you can
  pass a demonstration/grasp proposal, and refuses to run without one.
- **Labels:** each row records its `source`: `geometry` (failed geometry, free negative),
  `physical` (Genesis result), `untested` (budget ran out, **unlabelled**), `control_failed`
  (all-finger control failed, so physics is not trusted, **unlabelled**). The minimum count is
  left empty rather than guessed when a smaller subset is unlabelled.
- **Evaluation:** `GroupKFold` by object category, so objects are never in both train and test.
  Reported on all rows and physical-only rows separately (geometry negatives inflate accuracy),
  with a "smallest predicted-feasible subset is truly feasible" rate and a baseline comparison.
- **Inference:** choose the smallest subset with P(feasible) >= threshold (ties: higher P). If none
  reaches it, the most likely subset is returned with a `FALLBACK` flag.

### 9.2 Policy (`dexcanvas/policy/`, needs `torch`)

```bash
dexcanvas policy train traj_00000099 --model finger_selector.joblib --out policy.pt   # uses the selector
dexcanvas policy train traj_00000099 --fingers thumb+index --fingers thumb+index+middle --out policy.pt
dexcanvas policy eval  traj_00000099 --fingers thumb+index --policy policy.pt
```

- One network for every configuration: observations/actions use the fixed 28-DoF layout, removed
  fingers are zero-padded, the 5-bit finger mask is in the observation, and the action mask is
  derived from it inside the network, so removed DoFs always output exactly 0.
- Actions are bounded target deltas (`spec.SCALE`); episodes have a fixed horizon.
- **BC:** the scripted pick-and-drop plan is replayed as actions with Gaussian noise; only
  successful episodes are kept. **PPO:** initialised from BC, reward = object-path tracking +
  contact bonus - object-lost penalty, with a small BC regulariser.
- Success uses the same pass/fail logic as the scripted physical test.

### 9.3 Limits (read before trusting numbers)

- Written and unit-tested offline. **Not executed here:** Genesis (batched envs, `get_contacts`
  shape, per-env reset), `torch` code (`learn.py`), XGBoost, trimesh sampling. Expect to fix API
  details in `policy/env.py` (`_batched_*` helpers) on first run.
- ML tests use synthetic data with rule-based labels; they prove the plumbing, not accuracy on
  DexCanvas. DexCanvas has only ~22 object categories, so grouped CV has few groups and
  generalisation to genuinely new shapes is uncertain.
- The expert is a scripted plan for one object/trajectory; if it never succeeds for a config,
  `policy train` stops with an error instead of training on nothing. Plain BC (no DAgger) and
  PD gains / reward weights / thresholds are untuned defaults.
- The policy is trained for one object at a time (object descriptor is only a weak hint).

## 10. The five experiments (`dexcanvas experiment N`)

Code: `src/dexcanvas/experiments/`. Each experiment writes `results/exp<N>_*/` with CSV tables,
`summary.json`, PNG figures and `manifest.json` (parameters, seeds, library versions).

| # | Question | Command (sketch) | Needs |
|---|---|---|---|
| 1 | Which fingers are redundant, and does the importance score actually predict removability? | `dexcanvas experiment 1 --ids-file ids.txt` | DexCanvas data |
| 2 | Can ML predict the minimum subset? Seen vs unseen objects, feature ablations, external data | `dexcanvas experiment 2 --ids-file ids.txt --action-vocab a,b,c --external arctic=DIR hrdex=DIR` | + Genesis for physical labels (or `--geometry-only`) |
| 3 | Does geometric feasibility agree with Genesis pick-and-drop? | `dexcanvas experiment 3 --ids-file ids.txt --audit-frac 0.25` | Genesis |
| 4 | Full-finger vs reduced-finger policy (BC then PPO), matched conditions, several seeds | `dexcanvas experiment 4 ID --arm full=thumb+index+middle+ring+pinky --arm reduced=thumb+index --seeds 5` | Genesis + torch, GPU |
| 5 | Is the reduced hand cheaper at comparable success? | `dexcanvas experiment 5 --exp4-summary results/exp4_policy/summary.json` | output of 4 |

Design choices that matter for the claims you can make:

- **Experiment 1** also tests the importance score itself: remove the lowest-importance, the
  highest-importance and a random finger, and compare how often the geometry still passes.
  If "lowest" is not above the other two, the score is not finding redundancy.
- **Experiment 2** reports AUC/balanced accuracy (most subsets are infeasible), "seen objects"
  (GroupKFold by trajectory) next to "unseen objects" (by category) so leakage is visible,
  ablations (`base`, `base_no_task`, `base_no_object`, `subset_only`, `contact`, `contact_only`,
  `contact_no_loc`) and two trivial baselines (always thumb+index, always five fingers).
  Contact locations are in each object's PCA frame (rotation/sign invariant).
- **Experiment 3** runs physics on every geometry-passing subset AND on a random audit sample of
  geometry-failing subsets, so the geometry stage's false-negative rate is measured. Trajectories
  whose all-finger control fails are excluded from physical conclusions.
- **Experiment 4** matches everything between arms: seeds, object, the demonstration, the number
  of successful BC episodes, network, epochs, PPO iterations, reward, start-position jitter
  (+-1 cm, so evaluation is not one repeated episode). Reported with bootstrap intervals over
  seeds and paired (by seed) differences; "comparable" means a non-inferiority test with an
  explicit margin (default 10 points of success), not similar-looking means. Use >= 5 seeds;
  with 3 the interval is very wide and will usually fail to show non-inferiority.
- **Experiment 5** adds the static cost (actuated finger DoF, active DoF) to the measured
  finger actuator work, action jerk, steps to threshold and training time. The policy network is
  the same size for every arm, so parameter count is not a saving.

### External datasets (ARCTIC, HRDexDB)

`experiments/external.py` converts hand keypoints + object poses into the pipeline's
`Trajectory` using **proximity contacts** (fingertip/joint within 1 cm of the posed object).
Read its docstring before using it:

- these datasets have no contact forces, so force-based geometry metrics and `c_force_*`
  features become proxies with a different meaning than on DexCanvas; expect a domain gap, and
  treat the `base` model as the fair comparison;
- external labels are geometry-only (no robot rollout exists for those grasps);
- ARCTIC shows bimanual articulated objects, not rigid pick-and-drop; use rigid, right-hand,
  lift-like segments only. For HRDexDB I confirmed (arXiv 2604.14944) that it is MANO-based
  human grasping over 100 objects, but not its file layout;
- no converter is shipped. You supply `.npz` files in the documented contract with explicit
  keypoint names (the order is never guessed, because a wrong order swaps fingers silently).

### What has and has not been run

Run here (synthetic data only, plumbing): aggregation, statistics, file writing, the adapter,
the 63-test suite. **Not run anywhere yet:** every experiment on real DexCanvas, ARCTIC or
HRDexDB; every Genesis call; every torch call. No result in this repository is a finding.
Plan for compute: experiment 4 trains `arms x seeds` policies (each BC + PPO + evaluation);
start with 1 object, 2 arms, 2 seeds and few PPO iterations to find the API problems in
`policy/env.py` before launching the full run.
