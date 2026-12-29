# dexcanvas-genesis

Stream, inspect, validate and replay individual DexCanvas trajectories in Genesis **without
downloading the 958 GB release**. One trajectory costs a Parquet footer + one row group (or one
~100 MB shard as fallback) plus a few hundred KB of hand/object assets, held in a size-capped
temp cache.

## Tech stack

What each tool does here. "Included" means `pip install -e .` installs it.

| Area | Tool | Used for | Install |
|---|---|---|---|
| Data and streaming | [DexCanvas](https://huggingface.co/datasets/Dex-GEM/DexCanvas) | The source of the human grasp recordings: hand motion, contacts, forces, hand models and object meshes. | streamed |
| Data and streaming | [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Reads single files or byte ranges from the Hugging Face dataset or storage bucket. | included |
| Data and streaming | [PyArrow](https://arrow.apache.org/docs/python/) | Reads trajectories and selected columns from the Parquet shards. | included |
| Geometry and simulation | [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | Replays the hand and object, draws the overlays and records video. | `[genesis]` extra |
| Geometry and simulation | [URDF](https://wiki.ros.org/urdf) | Describes the 28-DoF, MANO-derived hand that Genesis loads. | file format |
| Geometry and simulation | [trimesh](https://trimesh.org) | Loads object meshes for replay and for the contact check. | included |
| Geometry and simulation | [fast-simplification](https://github.com/pyvista/fast-simplification) | Reduces very detailed object meshes before they are loaded. | included |
| Geometry and simulation | [NumPy](https://numpy.org) | Holds trajectories and contacts, and runs the data checks. | included |
| Geometry and simulation | [SciPy](https://scipy.org) | Handles rotations and nearest-point searches. | included |
| Geometry and simulation | [PyTorch](https://pytorch.org) | Required by Genesis. | separate |
| Tooling | [Python](https://www.python.org) | The language of the whole package and its `dexcanvas` command, versions 3.10 to 3.13. | required |
| Tooling | [Rerun](https://rerun.io) | Runs the dataset authors' own replay, used as a visual reference. | separate |
| Tooling | [pytest](https://pytest.org) | Runs the offline test suite. | `[dev]` extra |

Install PyTorch first, as shown in section 3. Rerun belongs in its own environment, using the
requirements file that ships with the dataset's replay script.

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
  │  validate.py / analysis.py   (data checks; per-finger contact activity)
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
pytest -q                                              # offline tests, no network needed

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

- **Contact analysis:** `analysis.finger_activity` gives [T,5] finger activity and force. Write
  derived results to the bucket (`batch_bucket_files`), not to the dataset.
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
