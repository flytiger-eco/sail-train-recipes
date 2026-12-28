# GEAR-SONIC whole-body control

**PPO continuation works in a prepared environment. The clean Docker build remains unverified.** M890 and baseline each completed 2,000 updates from the official checkpoint. The [single-card results](#single-card-results) cover training, checkpoint reload, G1 tracking and three control modes. The continued policies both scored below the official policy on the native G1 panel.

The setup builds PhysX and Warp from pinned sources and stages the Python 3.10 Kit runtime. The measured environment used an additional rigid-body compatibility build because the pinned OpenUSD headers lack the TetMesh schema required by PhysX. Review the [remaining build requirements](#release-blockers-and-acceptance-scope) before provisioning a fresh machine.

## Components and Changes

| Component | Version / change and boundary |
| --- | --- |
| GR00T-WholeBodyControl | `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`; `gear_sonic`, Hydra, TRL PPO and Accelerate |
| IsaacLab | v2.3.2, `37ddf626871758333d6ed89cf64ad702aef127d0` |
| Isaac Sim / Kit host | pip Isaac Sim `4.5.0.0`, Kit `106.5.0.162521` |
| Python / Torch | Python 3.10, PPU Torch 2.7.0 cp310, installed in a dedicated environment |
| PhysX | tag `107.3-omni-and-physx-5.6.1`, commit `09ff24f3279b735e672ff27b155cbf49f6296f4d`; GPU solver, Kit plugins and matching cp310 bindings require a fresh PPU build |
| PhysX patch | CUDA 13 / CCCL paths, strict single-device headless CUDA, cp310/pybind compatibility, Fabric/replicator guards and tendon setter; assembly adds the USD gravity workaround without replacing the paired tensor binding |
| Warp | v1.5.0, `75544dfa34d46262e05900c13fa66d91f35e63dd`; source rebuild, `sm_89`, dynamic PPU cudart/NVRTC, MathDx disabled, CUDA 13 and CUB iterator compatibility |
| WBC motion-loader patch | Drain producer queues before joining workers to avoid the historical producer/consumer lifecycle blockage; bounded worker cleanup |
| WBC gradient checks | Optional batched nonfinite detection with per-parameter fallback. Disabled by default. |
| Runtime dependencies | Exact versions for the Isaac Sim 4.5 components and IsaacLab dependencies, including test tools, video support, TensorBoard and Numba. The source packages install offline without dependency resolution. General PyPI downloads receive hashes at acquisition. |
| Training adapter | Parameterized source/venv/staging paths, Kit-before-heavy-import ordering and PPU operator shims; removes historical forced exits and releases visualization and replication callbacks, tensor views, the environment and Kit in that order |
| Adapter deviations | Historical glob acceleration and memory-probe instrumentation are not included. Startup timing and cleanup equivalence to the historical adapter have not been established |
| CUDA ELF helpers | Retarget CUDA runtime dependencies in the fresh Torch and TorchVision wheels, including the image extension. Repair GNU version hashes and record per-library changes. Binary compatibility still requires runtime tests. |
| Device helper / launcher | Explicit non-negative idle host index, exactly one card mapped to container index 0, host/container UUID checks and rechecks before training; no default or fixed excluded host card |

Repository files:
- [Dockerfile](../../../dockers/Dockerfile.EmbodiedAI.GEAR-SONIC-NVlabs)
- [PhysX patch](../../../dockers/patches/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs.physx1073.patch), [Warp patch](../../../dockers/patches/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs.warp150.patch), [WBC patch](../../../dockers/patches/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs.wbc.patch)
- [Source pins and unresolved inputs](../../../dockers/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs/source-lock.json)
- [Historical runtime inventory](../../../dockers/requirements/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs.runtime.txt)
- [Source/build/runtime helpers](../../../dockers/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs/)
- [Named setup entry](./setup_EmbodiedAI.GEAR-SONIC-NVlabs.sh), [named host training entry](./train_EmbodiedAI.GEAR-SONIC-NVlabs.sh), [training command contract](../../../dockers/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs/training-command.json); `setup.sh` and `train.sh` are compatibility aliases
- [Offline delivery checks](./verify_offline.py), [historical results](./reports/training-results.json.gz)

### Fresh-Build Boundary

The payload ships patches and Python/C helpers, not historical checkouts, venvs, registry caches, compiled libraries, datasets or checkpoints. Docker build fetches seven immutable Git trees (WBC, IsaacLab, PhysX, Warp, OpenUSD, SMPLSim and smplx), materializes LFS and applies the delivered patches. It explicitly clears LFS include/exclude filters for acquisition and object verification: the pinned WBC `.lfsconfig` otherwise excludes `motionbricks/out/**`, leaving unresolved checkpoint pointers. The upstream configuration is not edited; nested attributes and the complete tracked file set are checked. Setup copies and verifies those source manifests in a new workspace, uses private Packman, home and cache directories, obtains Python `3.10.18-nv1`, builds the local dependency wheels and runs `pip check` with no ignored failures.

`setup_runtime.py` invokes `build_sources.sh` (SDK/GPU/PVD/Warp), then `build_omni.py` (USD 22.11 headers, physicsSchemaTools, manual premake generation and explicit omni make targets), and `assemble_runtime.py` (twelve extensions, official cp310 schema, headless URDF and freshly compiled bundled Warp). Fetch precedes dependency-link replacement; no later general repo build may overwrite those links. No `make -k`, historical `.so` input or suppressed build failure is used.

Platform inputs are the selected base image's PPU SDK/compiler/system libraries and the explicitly URL/SHA-pinned PPU Torch/torchvision/Open3D wheels. Official Isaac Sim `4.5.0.0` / Kit `106.5.0.162521` wheels provide the host USD libraries and host-compatible foundation/cooking/schema pieces; official `repo.sh precache_exts` obtains localcache/kvdb. These are disclosed **prebuilt official components**, not source-built PhysX replacements. Interface-version changes and local extension relabeling do not prove cross-generation ABI compatibility.

`download-sha256.json`, `wheel-sha256.json`, `assembly.json` and `setup-status.json` record acquisition/build identities. General PyPI versions are pinned, but their hashes are recorded at first acquisition (TOFU), not supplied as a published all-wheel lock. Registry archive identities and a clean install remain release checks. `setup-status.json ready=true` means the build/structural assembly completed, not that Kit or PPO was accepted. The launcher rehashes the complete executable closure (including Python and workspace-local USD/Packman link targets), checks file-set changes and hashes drivers rather than trusting `release_ready`.

### Why the dependency pins matter

IsaacLab requires `flatdict==4.0.1` and its RL package requires `packaging<24`. The recipe uses `packaging==23.2` with `wheel==0.45.1`. The flatdict source build also imports `pkg_resources`, supplied by `setuptools==80.9.0`. The offline test checks the list before a build. Keep the runtime `pip check` and the separate Kit and training checks enabled when refreshing any package.

### Checkpoint loading

The checkpoint reader imports TRL, Transformers and TorchVision. If TorchVision cannot load its native extension, the error may surface as a missing `PreTrainedModel` or `torchvision::nms`. The setup records separate library audits for Torch and TorchVision. Check the native operators and load the verified release checkpoint before training. Successful CPU loading alone does not establish device compatibility.

### Native extension build

The pinned PhysX source declares two USD link lists. The headless build updates both and rejects an unexpected match count. OpenUSD uses the Python 3.10 headers and library from the selected interpreter, Boost.Python from the host and the TBB component from Packman. The foundation build target prepares the local cache and key-value store extensions before the parallel build. The runtime uses the Isaac Sim foundation. The offline checks cover source edits and input selection. An actual build and a Kit launch remain necessary.

## Prerequisites and Storage

Supply an accessible Ubuntu/apt-compatible PPU base image explicitly, preferably by immutable image digest. It must contain `/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc` and a compatible driver/runtime stack; Docker build checks this. The image also needs Python 3.10 or newer for build orchestration; setup obtains a separate Python 3.10 training interpreter. An arbitrary newer SAIL image is not automatically compatible. No base-image identity has been accepted for this candidate.

A preliminary no-network, no-device check of `pkg.flytiger-eco.com/docker_release/ppu@sha256:dc2b8b1e77e3ac3d12c634816d170e8357c88dc3b944f9bca664d157d2a442f3` found PPU nvcc CUDA 13.0, Python 3.12.3, apt and glibc 2.39. This is a traceable base-image candidate, not proof of this recipe's build, cp310 dependency closure, Kit loading or training compatibility.

The setup builds SMPL-X and SMPLSim. Check the [SMPL-X terms](https://github.com/vchoutas/smplx/blob/main/LICENSE) and [SMPLSim license](https://github.com/ZhengyiLuo/SMPLSim/blob/b5c08720503ad5fff64050c4d289c42d947fcf8d/LICENSE) before acquiring or installing those dependencies. Use only assets and packages authorized for your intended purpose. The Kit license and gated dataset access are separate.

Read the [Isaac Sim installation/license guidance](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/install_python.html) before explicitly supplying `ACCEPT_ISAAC_EULA=yes`. This recipe never accepts the license for you. Network access is needed to GitHub/LFS, official Packman/Kit registries, PyPI/NVIDIA PyPI, the pinned PPU wheel service and Hugging Face. BONES-SEED is gated: obtain authorized access to [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) and configure `HF_TOKEN` locally if required. Do not paste tokens into commands saved in logs or the repository.

Use a new workspace outside the checkout/build context. Models belong under `/cpfs/models`, datasets under `/cpfs/datasets`, and source/build/logs under that workspace. Downloads plus extracted and converted data can require hundreds of GB; check available storage first. Failed builds/downloads remain evidence; use new output directories for retries. Do not mount historical runtimes, venvs, caches or locally compiled physics libraries.

Select an idle host card explicitly. The conservative guard requires memory below 100 MiB, zero utilization and no compute applications; unknown or high-baseline responses are rejected, not waived. Expose only that card, compare UUIDs and recheck before training. No other workload is stopped. Container local index 0 is not a default host selection.

## 1. Build the Pinned-Source Image

Run from a clean SAIL checkout containing only published recipe files, not a working copy with historical workspaces, venvs, caches or model/data artifacts. `.gitignore` does not filter Docker build contexts. Keep build outputs outside the checkout; no scene-specific `.dockerignore` or alternative build wrapper is supplied. Fill in all blank values first. The following is the implemented workflow, not an executed acceptance record.

```bash
export REPO_ROOT=  # Your absolute SAIL repository checkout
export WORK_BASE=  # Existing writable parent outside the checkout
export BASE_IMAGE=  # Accessible compatible PPU SDK image, preferably an immutable digest
: "${REPO_ROOT:?Set REPO_ROOT}"
: "${WORK_BASE:?Set WORK_BASE}"
: "${BASE_IMAGE:?Set BASE_IMAGE}"
cd "$REPO_ROOT" || exit 1
export NAME=EmbodiedAI.GEAR-SONIC-NVlabs
export IMAGE=embodiedai-gear-sonic-nvlabs:build-candidate
DOCKER_BUILDKIT=0 docker build --network=host --build-arg BASE_IMAGE="$BASE_IMAGE" \
  -f "dockers/Dockerfile.$NAME" -t "$IMAGE" .
```

Add `--no-cache` to re-fetch sources instead of reusing Docker layers; this does not rebuild the base image. Require a zero build exit code and retain the image ID, layer history and pinned-source/patch verification evidence. Docker build acquires sources without accepting the Isaac Sim/Kit license; the explicit license decision gates the later setup step. The subsequent `sleep infinity` process proves only container liveness.

The official step-41550 checkpoint references `trl.trainer.utils.OnlineTrainerState`. The standalone checkpoint reader mirrors the pinned WBC PPO trainer’s alias for the class in TRL 0.28. This keeps the original checkpoint intact. The alias does not make arbitrary pickle files safe to load.

## 2. Create a New Single-Card Container

Select and check an idle card before exposing it. The launcher later validates the same-path mounts and exact single-card mapping.

```bash
: "${WORK_BASE:?Set an existing workspace parent outside the checkout}"
export PPU=  # Explicit idle host card index
: "${PPU:?Set PPU}"
python3 -B "dockers/embodied_ai/$NAME/device_guard.py" --index "$PPU" || exit 1
STAMP=$(date +%Y%m%dT%H%M%S)
export ROOT="$WORK_BASE/gear_sonic_$STAMP"
export CONTAINER=gear-sonic-$STAMP
(
  set -euo pipefail
  [[ "$WORK_BASE" = /* && "$WORK_BASE" != / && "$WORK_BASE" != *[[:space:]]* && -d "$WORK_BASE" && ! -L "$WORK_BASE" ]]
  mkdir "$ROOT"
  docker run -d --name "$CONTAINER" --network=host --ipc=host \
    --cap-add=IPC_LOCK --ulimit memlock=-1:-1 \
    --device=/dev/alixpu --device=/dev/alixpu_ctl \
    --device="/dev/alixpu_ppu$PPU:/dev/alixpu_ppu0" \
    -e GEAR_ASSET_ROOT="$ROOT/isaac-assets" \
    -e ROOT="$ROOT" -v "$ROOT:$ROOT" \
    -v /cpfs/models:/cpfs/models -v /cpfs/datasets:/cpfs/datasets \
    "$IMAGE" sleep infinity
)
```

Do not use `--privileged`, expose all cards or borrow an existing training container. If the driver does not support this device mapping, the UUID check must fail; do not bypass it.

## 3. Build and Assemble the Fresh Runtime

```bash
export ACCEPT_ISAAC_EULA=  # Set yes only after reading and accepting the terms yourself
: "${ACCEPT_ISAAC_EULA:?Explicit license decision required}"
docker exec -e ROOT="$ROOT" -e ACCEPT_ISAAC_EULA="$ACCEPT_ISAAC_EULA" -e J=16 \
  "$CONTAINER" bash "/opt/$NAME/setup_$NAME.sh" > "$ROOT/setup.log" 2>&1
```

The pinned PhysX Packman launcher bootstraps Python `3.10.18-nv1-linux-x86_64` in the private workspace. Setup links `runtime/python310` to that package and checks the exact interpreter version before creating the virtual environment. A second pull from the general Packman registry can fail even when the bootstrap archive is available.

Setup now performs acquisition, compilation and assembly. Any failure is propagated. Only a completed build produces `$ROOT/setup-status.json`; a partial build cannot enable training. Do not edit a receipt or flip a release flag. Successful setup is still **not Kit-load or PPO acceptance**. Review acquisition hashes, compiler/linker failures and assembly provenance before proceeding.

## 4. Acquire and Prepare Official Training Inputs

The plane experiment needs the Isaac Sim 4.5 Grid USD and three textures. Run the host helper below with curl and sha256sum available. It verifies each file and rejects unexpected content without overwriting it. The container receives the mirror through GEAR_ASSET_ROOT. This mirror covers only the ground asset. Kit extensions including isaacsim.storage.native must still be available at startup. A standalone USD load does not verify training or Kit shutdown.

Official model/checkpoint/SMPL source: [nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC). Robot CSV source: [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed). The metadata step freezes immutable revisions, LFS SHA256/size and ordinary-file Git blob identities. Review and retain this lock; later users must use that same lock, not resolve `main` again to claim identical inputs. No published model/data lock has yet been accepted for this candidate.

```bash
# Stage the official 4.5 Grid file and textures before launching the plane task.
bash "$REPO_ROOT/best_practice/embodied_ai/$NAME/prepare_ground.sh" "$ROOT/isaac-assets"
export ASSET_LOCK="$ROOT/official-assets.lock.json"
export MODEL_INPUT="/cpfs/models/gear-sonic-input-$STAMP"
export DATA_INPUT="/cpfs/datasets/gear-sonic-input-$STAMP"
PY310="$ROOT/runtime/venv310/bin/python"
DRIVERS="/opt/$NAME/drivers"
docker exec -e HF_TOKEN "$CONTAINER" "$PY310" "$DRIVERS/acquire_assets.py" lock \
  --output "$ASSET_LOCK"
# Review the frozen identities before downloading the large inputs.
docker exec -e HF_TOKEN "$CONTAINER" "$PY310" "$DRIVERS/acquire_assets.py" fetch \
  --lock "$ASSET_LOCK" --model-dir "$MODEL_INPUT" --data-dir "$DATA_INPUT"
docker exec "$CONTAINER" "$PY310" "$DRIVERS/prepare_motion.py" \
  --root "$ROOT" --data-dir "$DATA_INPUT" --fps-source 120 --workers 4
```

The downloader uses only the selected immutable revisions, verifies size/content before and after copying, streams the seven SMPL parts in explicit aa–ag order, rejects unsafe archive paths/links/duplicates and retains download evidence. The converter runs the pinned WBC implementation with explicit 120→30 FPS; every CSV must convert successfully. The official default filter rules and metadata exception are retained, with flattening collisions rejected and complete input/output hashes recorded. Historical source-FPS equivalence remains unverified; do not label this an identical historical-data replay.

### Use previously downloaded official inputs offline

With the same reviewed lock, you can skip Hub access by supplying a JSON object at `$ROOT/local-inputs.json`. Map every locked filename to an ordered array of absolute file paths visible inside the container. Use one element for a complete file and list split chunks in numeric order. Model and config files must be under `/cpfs/models`, and archives under `/cpfs/datasets`. Only use original input bytes that match the lock. This option does not reuse extracted data or a prior runtime.

The first command reads the files without writing outputs. The second replaces the online fetch command above. It checks the inputs again, copies them to new output directories, verifies the copies, and extracts the archives. Then run the same motion preparation command.

```bash
docker exec "$CONTAINER" "$PY310" "$DRIVERS/acquire_assets.py" verify-local \
  --lock "$ASSET_LOCK" --local-inputs "$ROOT/local-inputs.json"
docker exec "$CONTAINER" "$PY310" "$DRIVERS/acquire_assets.py" fetch \
  --lock "$ASSET_LOCK" --local-inputs "$ROOT/local-inputs.json" \
  --model-dir "$MODEL_INPUT" --data-dir "$DATA_INPUT"
```

## 5. Launch Real Continuation Training from the Host

The [batched gradient check](#optional-batched-gradient-check) is optional. The command below uses the original checks unless you enable it explicitly.

```bash
export TERRAIN=plane
export RUN_NAME="seed1337-$STAMP"  # New name; model/log outputs refuse reuse
export SEED=1337
bash "best_practice/embodied_ai/$NAME/train_$NAME.sh"
```

The launcher verifies runtime/driver hashes and complete official motion file sets, rejects privileged/broad device access and shadow mounts, compares idle host/container UUIDs, copies the official checkpoint into a unique `/cpfs/models/gear-sonic-$RUN_NAME` directory, rechecks input identities inside that container and invokes actual `train_agent.py`. Full training-state pickle loading is deliberately trusted only after official source/content checks; a hash is not a pickle sandbox. Logs live under `$ROOT/runs/$RUN_NAME`. Repeat with `SEED=2026` and a new run name only when the card is idle.

The contract preserves `+exp=manager/universal_token/all_modes/sonic_release`, 4096 environments, 24 steps/environment and the PPO/network/reward configuration. Resume step must be 41550 and the **absolute** target is 43550: 2000 additional iterations, not 43550 new iterations. `TERRAIN=plane` explicitly accepts the historical deviation from official `trimesh`. No replacement dataset or from-scratch run is used.

A successful training receipt requires actual PPO end step 43550, freshly assembled GPU/tensor libraries observed in process mappings, environment/application cleanup, process exit 0 and a separate `last.pt` reload at step 43540 (`save_last_frequency=20`). No forced exit substitutes for cleanup. These checks do not prove improved policy quality or cross-card equivalence; no such current-recipe receipt exists yet.

## Single-card results

### Runtime requirements for the diagnostic

The published build still needs a clean installation test. The pinned OpenUSD revision lacks the tetrahedral mesh schema expected by the PhysX plugin. The measured M890 environment used a separate compatibility build for this rigid-body workload. It also used additional system libraries, a writable Kit copy per run, native TorchVision operators and an SDK runtime compiler mapping. This recipe does not ship that environment or support tetrahedral meshes through that adaptation.

Before timing the longer run, a separate 20-update continuation on M890 reached step 41,570, shut down normally and reloaded its checkpoint in a fresh process. All 27 checked policy matrices and all seven checked value matrices changed. Repeat these checks after a device move. Record the software versions, input hashes and sampled motion keys before comparing results. The short check confirms that the optimizer updated weights. It cannot establish motion quality.

### Training throughput

Both systems resumed the official policy at step 41,550 with seed 1337, plane terrain, 4,096 environments and 24 steps per environment per update. Both reached 43,550. Each independently reloaded the last periodic checkpoint at **43,540**, which reflects 1,990 updates. The save interval was 20 updates.

| System | First update (s) | Logged time for updates 2–2,000 (s) | Environment steps/s |
| --- | ---: | ---: | ---: |
| baseline | 6.10 | 5,414.06 | 36,296 |
| M890 | 399.48 | 8,292.87 | 23,696 |

M890 reached **65.29%** of baseline throughput. Divide `1,999 × 4,096 × 24` by the sum of the logged iteration times after the first update, including pauses recorded by the trainer. Each system used its own framework build. The historical chart below uses a different averaging method.

All 129,785 robot motion files matched by key and content. Only one key occupied the same index in both directory traversals. Both trainers skipped incompatible adaptive sampler statistics. The first ten logged motion keys differed at every corresponding position. The policies trained on different samples despite the shared seed.

### G1 on each native system

Each system evaluated the official checkpoint and its own continued policy on the same 128 motions. Both continued policies finished fewer motions and had higher global error than the initial policy. Mean per-joint position error (MPJPE) weights motions by frame count. Local error removes root translation. Global error retains world coordinates.

| Policy | Evaluator | Completed / 128 | Mean progress | Local MPJPE (mm) | Global MPJPE (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| Official | baseline | 125 | 98.22% | 27.64 | 142.25 |
| Official | M890 | 126 | 98.79% | 27.64 | 142.65 |
| baseline | baseline | 122 | 98.05% | 29.86 | 166.63 |
| M890 | M890 | 120 | 96.29% | 29.43 | 176.14 |

### Three control modes on one M890 host

A second M890 host evaluated both saved policies on the same physical device within each mode. Here the labels identify **where the policy was trained**. The M890 policy completed all three modes on 115 motions and the baseline policy on 114. They shared 107 such successes.

| Mode | Trained on | Completed / 128 | Mean progress | Local MPJPE (mm) | Global MPJPE (mm) |
| --- | --- | ---: | ---: | ---: | ---: |
| G1 | baseline | 123 | 98.00% | 29.99 | 183.75 |
| G1 | M890 | 120 | 96.29% | 29.43 | 176.14 |
| Teleop | baseline | 119 | 96.45% | 32.69 | 148.11 |
| Teleop | M890 | 120 | 96.81% | 31.67 | 168.17 |
| SMPL | baseline | 122 | 97.81% | 30.31 | 196.27 |
| SMPL | M890 | 122 | 96.88% | 29.98 | 204.40 |

![Shared and policy-specific completions across three control modes](reports/control-modes.png)

The [paired outcomes](reports/control-modes.csv) count each motion once per row. All 128 G1 records for the M890 policy matched across M890 hosts on completion, progress and both position errors. Repeating the six evaluations with termination logging reproduced all 768 records. The 200 mm ankle position limit triggered 20 of 22 M890 early stops and 18 of 20 baseline early stops. The remaining events involved wrist or anchor height. These triggers identify the stopping rule. They do not isolate a hardware cause.

### G1 repeatability on a common evaluator

The same two policies at step 43,540 repeated the G1 panel with evaluation seeds 1337, 42 and 2026. Each seed used a single M890 for both policies. The last pair ran on a different card. Initialization was randomized. These are repeated evaluations of the same 128 training-library motions and the same weights.

| Trained on | Completed / 384 | Finished for all seeds / 128 | Local MPJPE (mm) | Global MPJPE (mm) |
| --- | ---: | ---: | ---: | ---: |
| baseline | 362 | 114 | 29.812 | 170.147 |
| M890 | 366 | 116 | 29.117 | 175.809 |

The M890 policy completed four more trials, with 5.66 mm higher mean global error. The difference changed sign across seeds. Errors give each seed the same weight. See the [panel metrics](reports/g1-seeds.csv) and [outcomes by motion](reports/g1-seeds-motions.csv). Use the protocol below with each evaluation seed. Keep the 200 mm ankle threshold and the same ordered motion keys.

### Runtime portability check

For each frozen policy, a 24-step G1 replay across 128 environments matched the restored environment on all [294,912 compared elements](reports/fresh-pairs.csv). The check compares each checkpoint against itself across runtimes. It covers actions, rewards, terminations, joints and root poses. This isolated environment reused SDK and Kit caches and the rigid-body compatibility build. It omitted the SMPL-X and SMPLSim installations. Kit reported DynamicControl and IPhysxFabric startup errors. A full clean build and a complete rollout in that environment remain outstanding.

### Evaluation protocol

1. Sort robot motion filename stems by SHA-256 of the UTF-8 stem, excluding metadata. Select the first 128 and verify both robot and SMPL file digests. Pass the ordered keys to `manager_env.commands.motion.filter_motion_keys` and set `motion_lib_cfg.max_unique_motions=128` under that command.
2. Run the upstream `im_eval` callback once per policy and mode with 128 environments, seed 1337, plane terrain, frame zero, startup randomization enabled, `run_eval_loop=False` and an explicit `eval_output_dir`. Merge `tracking/eval` with the checkpoint configuration and retain the foot-position rule. SMPL can also activate G1 internally.
3. Check motion order, failed identities, completion totals and finite errors in `metrics_eval.json`. Verify normal shutdown separately. The prepared runtime logged Kit component initialization errors with Fabric disabled.

The three modes reuse 128 motions from the training library. One pair of continuations cannot establish accuracy on unseen motions or cross-system equivalence. The historical cross-card decision remains unchanged.

## Historical Training Results

These figures are generated solely from the four gzip-compressed historical CSV files. Each seed has all 2000 contiguous iterations, 41551–43550. The [result snapshot](./reports/training-results.json.gz) records identities, first-100 / last-100 / all-2000 means and the independent cross-card judgement. They are not current-recipe results.

![Historical GEAR-SONIC reward, episode length and tracking records](./reports/training-metrics.png)

![Historical GEAR-SONIC logged collection, learning and iteration performance](./reports/training-performance.png)

Pale lines show every raw sample; dark lines show trailing means using up to 100 iterations. No samples are excluded. These are real training-record plots, **not robot screenshots or saved motion trajectories**. The included CSVs contain no camera frames or poses, so no visual walking demonstration is claimed or fabricated.

| Historical result | Seed 1337 | Seed 2026 |
| --- | ---: | ---: |
| Process exit code | 0 | 0 |
| Completed additional iterations | 2000 | 2000 |
| Recorded end iteration | 43550 | 43550 |
| Last saved checkpoint global step | 43540 | 43540 |
| Whole-run duration (s) | 8873.5 | 8784.2 |
| Mean reward, first 100 → last 100 | 21.161231 → 14.042346 | 20.298529 → 14.706310 |
| Body position error (m), first 100 → last 100 | 0.044078 → 0.053471 | 0.048514 → 0.053127 |
| Anchor position error (m), first 100 → last 100 | 0.253624 → 0.314882 | 0.240632 → 0.308322 |
| Timeout fraction, first 100 → last 100 | 0.720642 → 0.648021 | 0.682585 → 0.644587 |
| Logged steps/s, mean of all 2000 rows | 24025.8295 | 24226.9345 |
| Logged iteration time (s), mean of all 2000 rows | 4.093430 | 4.059515 |

Reward decreases and position errors increase across these windows. These measurements do **not** establish improved precision, convergence or held-out motion generalization. Curriculum and motion resampling change the sampled training distribution; no fixed-distribution independent evaluation is included. The performance fields are means of logged per-iteration values, not total transitions divided by complete wall time, a pure-kernel benchmark, or an M890-versus-other-card speedup.

Historical limitations:
- Terrain was changed to `plane`; official `sonic_release` uses `trimesh`. This is not a paper-equivalent terrain reproduction.
- `save_last_frequency=20` and `save_frequency=2000`: the final marker is 43550, but the last checkpoint is 43540. The final ten iterations' weights were not saved by the historical callback. Do not relabel that checkpoint as 43550.
- Each saved checkpoint is 456733483 bytes. Seed 1337 SHA256: `d04bc39e5a8f86ca101851777b520d6d4bb6d74972442aa270ff03563de52f3b`; seed 2026: `ac31edb09e973aa58098b074451ffa77d8cb199b99e23003a1539a084aa4affc`. These are historical **output** identities, not download URLs or input-checkpoint locks. Weights and original large logs are not included.
- Historical process exit 0 used a forced exit; normal shutdown was not accepted. The short diagnostic below uses normal cleanup. The full fresh build still needs acceptance.
- The historical frozen v3 cross-card protocol ended in **FAIL**, including `anchor_pos_err_m`, `mean_reward` and `timeout_frac`. Pilot thresholds have confounding effects and the single seed-pair envelope lacks a dispersion estimate. Training completion and cross-card equivalence are distinct conclusions.

The [asset manifest](./reports/visualization-assets.json) records figure, CSV, snapshot and generator hashes. To regenerate the figures, use an existing Python environment with Matplotlib and a **new** output directory; no PPU, original workspace, checkpoints or retraining are needed. Outputs refuse overwrite. Rendering hashes can vary with Matplotlib versions; source-data hashes must remain identical.

```bash
export PLOT_ROOT=  # New output directory outside the checkout
: "${PLOT_ROOT:?Set a new plot output directory}"
mkdir "$PLOT_ROOT" || exit 1
MPLCONFIGDIR="$PLOT_ROOT/matplotlib" python3 -B \
  "best_practice/embodied_ai/$NAME/reports/plot_training_results.py" --output-dir "$PLOT_ROOT"
```

### Single-card comparison

![Logged rates and phase times for matched continuation runs](../performance/wbc.png)

The historical v3 comparison covers every iteration from 41551 through 43550 for seeds 1337 and 2026 on each system. Each update collected 4,096 × 24 environment steps. Averaging logged rates equally across updates and seeds gives **24,126 steps/s on M890 and 35,304 on baseline**. The phase chart averages the logged collection and learning times separately. It excludes process startup.

Learning accounts for 0.693 s of the mean per-update gap and collection accounts for 0.593 s. The frozen cross-card quality decision remains **FAIL**. For example, the final 100 updates for seed 2026 averaged reward 11.9795 on baseline and 14.7063 on M890, with timeout fractions 0.5576 and 0.6446. Retain the original acceptance gates when profiling either phase.

[Paired data and timing definitions](../performance/README.md)

## Release Blockers and Acceptance Scope

The [source lock](../../../dockers/embodied_ai/EmbodiedAI.GEAR-SONIC-NVlabs/source-lock.json) retains `release_ready=false`. The pending checks below are release-acceptance requirements, not omissions to be bypassed. Preflight verifies actual build receipts and hashes; without a valid receipt it returns 78 before Docker/device/training activity. A successful receipt allows a candidate runtime attempt but does not change release acceptance.

| Blocker | Required before a runnable release |
| --- | --- |
| `usd2211_sdk` | Validate the implemented pinned USD 22.11 header build and ABI=0 Boost/TBB/host-library closure |
| `usd_schema_tools_v022` | Compile and load the pinned schema helper and resolve the missing TetMesh schema in the PhysX build |
| `registry_extensions_1073` | Execute official precache and retain exact archive identities/checksums for localcache/kvdb 107.3 |
| `urdf_headless_extension` | Verify the staged 2.3.10+106.4.0 importer, native converter and loaded binding identity on a clean build |
| `training_tensors_pair` | Execute the implemented USD gravity workaround with actual matching binding/plugin identities |
| `python_wheel_closure` | Validate the supplemented install closure, publish hashes and test trusted official-checkpoint loading |
| `motion_conversion` | Acquire exact official inputs, execute the implemented converter/filter and reconcile historical source FPS |
| `normal_shutdown` | Fresh environment/application cleanup and actual process exit 0 without forced exits or ignored native crashes |
| Integrated assembly | Freshly execute and validate the implemented cp310/Kit/PhysX setup, host/container UUID guard and actual PPO launcher |

Offline checks are deliberately separate from runnable-release acceptance:

```bash
: "${WORK_BASE:?Set a writable offline-check parent outside the checkout}"
python3 -B "best_practice/embodied_ai/$NAME/verify_offline.py" --scratch-parent "$WORK_BASE"
```

Use Python 3.11 or newer for dependency-free TOML parsing in the offline checker; Python 3.10 requires the pinned `toml==0.10.2` package. Checks cover English payload and PNG metadata, personal-path removal, links/COPY closure, historical records, shell/Python syntax, complete runtime receipts/link targets, official asset locks, motion file sets, container isolation/shadow mounts, safe archives, source/device mocks and ELF helpers. Optional `--patch-source NAME=/path/to/upstream-git` inputs test each patch against pinned Git objects in isolated scratch trees, without modifying the source checkout. This is not full Git/LFS acquisition or runtime acceptance.

The included [offline receipt](./reports/offline-validation.json) covers 43 checks including the three patch round trips. The checker writes its results outside the checkout. Without exact upstream mappings it skips the corresponding patch tests.

Fresh Docker build, clean dependency closure, SDK/omni compilation, Kit loading, short/full PPO, checkpoint save/reload and normal shutdown remain outstanding. Base-image selection and an explicit license decision are required before those executions. Offline checks do not close the end-to-end task.

### Earlier continuation test before the shutdown fix

An isolated diagnostic run used an existing Kit 4.5 runtime with rebuilt GPU PhysX and Warp libraries, a precomputed file index, 128 environments and a temporary target of step 41552. The full index contained 129785 robot motions. Independent CPU reload confirmed the step advanced from 41550 to 41552 and all 27 policy and 7 value weight matrices changed. This test does not establish convergence or validate the clean build.

Two limitations affect interpretation of the result.

- The official checkpoint has 2598143 sampling bins. The filtered motion set produced 1012380. Upstream skipped restoration of episode and failure counters. Treat this as continuation with reset sampler statistics. Exact resumption also requires matching motion identities, ordering, frame counts and bin configuration.
- The application close call returned and wrote the end receipt, then Python exited with SIGSEGV (139). The launcher must still reject the run. Check the subprocess exit code even when the end receipt exists.

### Headless shutdown and short training validation

The Isaac Sim 4.5 extscache wheel contains URDF 2.3.10. A historical directory labeled 2.3.11 linked back to 2.3.10. Assembly now keeps the installed version, stages the commands and native plugin, and puts the native converter library on the loader path. Loading the full Kit asset conversion extension reproduced a crash after application close in a CPU-only test.

The training adapter disables command visualization after the last PPO update, unregisters the GridCloner callback for the current stage and releases the articulation references to the simulation view. This uses internal fields specific to the pinned IsaacLab version. Check their lifetime again before changing versions. The PhysX patch scopes the Python exclusion list to the replication callback under the GIL. The native path vector still owns the returned data.

The diagnostic ran in separate disposable containers with networking disabled. It used a 256-motion paired subset, 128 environments, seed 1337, 24 steps per environment and two PPO updates. It reused an existing Kit environment and native build objects. The incremental binding build used an equivalent narrower include set because the original Packman cache was unavailable. The production patch keeps the upstream precompiled header. Run the fresh build to validate the complete dependency chain.

The short test recovered step 41550 and wrote step 41552. It reused processed data without installing SMPL-X. The sampler skipped incompatible historical counts as in the earlier test. The following runs check scaling and motion indexing separately. Full data conversion, learning quality and cross-card acceptance remain separate checks.

Both short runs on devices 0 and 7 returned exit code 0 after closing Kit and reloading the checkpoint in a separate process. An independent CPU container compared all 55 policy and 17 value tensors with the earlier 256-motion run and across the two devices. Each tensor matched exactly. This comparison covers those tensors after two updates. The serialized files have different hashes, and the historical 2000-iteration cross-card verdict remains unchanged.

### 4096-environment smoke test

The same incremental build completed two PPO updates on one PPU with 4096 environments, 24 steps per environment, seed 1337 and the same 256 paired motion clips. It ran in a disposable network-disabled container, saved step 41552, shut down normally and passed a separate checkpoint reload. The policy and value networks updated 27 of 27 and 7 of 7 checked weight matrices, respectively.

The first update took 171.92 seconds including additional kernel compilation. The second took 3.82 seconds and reported 25721 environment steps per second. Device memory sampled approximately every two seconds reached 12102 MiB. A single warm iteration cannot establish sustained throughput. The test reused the motion subset, processed assets and existing runtime.

### Full inventory check on the existing runtime

An incremental test on the prepared runtime continued from update 41550 through 41570 with 4,096 parallel environments and 24 steps per update. The 20 updates covered 1,966,080 environment steps. The process exited normally and the saved policy and value networks passed a separate reload check. This run reused the existing installation, a prepared motion index and processed assets.

The index contained 129,785 robot clips. The recorded episode starts used 1,018 distinct robot clips. The sampler started fresh because the released checkpoint contained 2,598,143 intervals and the local motion index produced 1,012,380. The short run establishes neither full motion coverage nor convergence. A clean build and setup of this integrated recipe remain unverified.

### SDK cache reuse on the prepared runtime

![Seconds per update on M890 with two SDK cache states](../performance/wbc-cache.png)

This follow-up repeated the full inventory check twice on the same idle M890 in separate offline containers with the same image. Both runs used the same verified starting checkpoint, plane terrain, seed 1337, 4,096 environments and 24 steps per update. Each ran all 20 updates from step 41,550 to 41,570. The initial SDK cache had 612 KiB of compatibility files. The repeat started with a private copy of the populated 956 KiB cache.

| Measurement | Initial cache | Reused cache |
| --- | ---: | ---: |
| Container wall time (s) | 525 | 264 |
| Sum of logged updates (s) | 304.42 | 85.87 |
| First update (s) | 204.54 | 6.49 |
| Fifth update (s) | 24.45 | 4.11 |
| Updates 6–20 (steps/s) | 23,417 | 23,514 |
| SDK cache writes | 12 | 0 |
| Peak sampled memory (MiB) | 14,876 | 14,876 |
| Kit error lines | 48 | 46 |

The wall timer included initialization, training, saving, shutdown and checkpoint readback. It excluded staging the cache and inputs. The repeat finished 49.7% sooner. Compilation and startup dominate the observed difference. Host I/O and run order were uncontrolled. Pooling the last 15 updates as 1,474,560 steps divided by their logged seconds gives only a 0.41% increase. A single pair cannot establish a sustained training speedup.

**Quality checks.** Of the 129,785 indexed clips, 129,778 were paired. The two batches loaded 2,030 distinct clips with no missing inputs. The 11,443 episode starts drew 1,018 distinct clips. Both runs reset the incompatible sampler as described above. Load and draw logs matched byte for byte. Reward, entropy, episode length, body error and anchor error matched on every [logged update](../performance/wbc-cache.csv). The last five updates averaged reward 22.221538, body error 0.03956 m and anchor error 0.23274 m. Both networks changed from the initial checkpoint. An independent CPU reload found exact equality across the two final checkpoints for all 55 policy and 17 value tensors.

**Optional reuse.** Preserve a private copy of `/usr/local/PPU_SDK/rtccache` from a trusted, compatible runtime after training stops. For a disposable container, mount a writable copy before starting the job so it survives removal. In step 2, place `-v "${RTC_CACHE:?Set a private cache directory}:/usr/local/PPU_SDK/rtccache"` before the image name. Use an absolute host directory outside the workspace and data mounts. Initialize it with the required compatibility files. Use a separate copy per job and start from a matching seed cache when the image, driver, SDK or device changes. Keep the model, motion index, sampler settings and training budget fixed.

**Remaining limits.** Both processes shut down normally, but the logs contain Vulkan, extension and USD type errors. The prepared runtime reused processed inputs. These runs do not validate a fresh installation, all motions, convergence or the historical cross-device quality gate, which remains failed.

### Host affinity and gradient checks

The [single-card trials](../performance/wbc-tuning.csv) kept the prepared runtime, populated SDK cache, seed, starting checkpoint, indexed motions, 20 updates and checks above. Each job used one idle M890 in its own offline container. A and B in the CSV identify two physical devices. Trials ran in the listed order within each device. The diagnostic saved a checkpoint every update. Step 5 retains the longer training schedule and its original save cadence.

Compare throughput over updates 6–20 within the same device and timing mode. Wall time also includes startup, I/O and shutdown. Use `ppu-smi topo -m` to find the CPU list and NUMA node local to the device. To try local placement, insert `--cpuset-cpus="$LOCAL_CPUS" --cpuset-mems="$LOCAL_NODE"` before the image in step 2. Use only CPUs and memory nodes available to the job. Omit both flags for the control.

| Measurement on device A | Default placement | Local placement | Rate change |
| --- | ---: | ---: | ---: |
| Without events, default first | 23,514 steps/s | 23,876 steps/s | +1.54% |
| With events, local first | 23,726 steps/s | 23,914 steps/s | +0.79% |

![M890 PPO phase timings by host placement](../performance/wbc-ppo.png)

For the [PPO profile](../performance/wbc-ppo.csv), record start and end events on the current Torch stream at the trainer timer boundaries. Synchronize the end of each PPO update, then sum each phase over five epochs and four minibatches. Average the 15 retained updates. Stream intervals include host submission gaps. They do not measure device utilization or Tensor Core activity. On the local node, backward took 843 ms, forward 426 ms, and gradient checks plus clipping 273 ms out of 1,660 ms. The profile used the original checks.

#### Optional batched gradient check

The original loop transfers a Boolean result to the host for each NaN and infinity test. With `WBC_BATCH_GRAD_CHECK=1`, the single-device path reduces the same flags on the device and reads a single result on the finite path. Any flagged gradient triggers the original per-parameter check, diagnostic, gradient clearing and skipped update. Mixed devices keep the original loop. Gradient clipping, its 0.1 limit and the optimizer are unchanged.

Build the image and runtime with the updated WBC patch. In step 5, set `export WBC_BATCH_GRAD_CHECK=1` before training. Use `unset WBC_BATCH_GRAD_CHECK` to restore the default, or set it to `0` for an explicit control. Use a fresh run name for each job. The launch command records the flag in `launch.json`.

| Device A, local placement, no events | Collection (ms/update) | Learning (ms/update) | Steps/s |
| --- | ---: | ---: | ---: |
| Original checks | 2,430.6 | 1,685.7 | 23,876 |
| Batched checks | 2,423.3 | 1,652.7 | 24,118 |
| Option disabled | 2,425.9 | 1,676.4 | 23,969 |

Relative to the first local control, batched checks reduced learning time by 1.96% and increased the pooled rate by 1.01%. Relative to the subsequent run with the option disabled, the changes were 1.42% less learning time and +0.62% throughput. Device B achieved 24,134 steps/s with batching. Its subsequent control was stopped before training when a second process appeared on the device. That pair is excluded. No multi-device rate is reported.

**Validation.** The visible device and model inputs were checked before each run. Across completed trials, the 11,443 training draws, all 20 logged reward, entropy, episode length and tracking records, and 55 policy plus 17 value tensors matched the warm control. The first load and initialization draws sometimes differed before the training marker. The CSV lists the mismatches against the control. Final tensor equality covers this seed and short horizon.

A separate fault test compared the upstream and patched clipping methods with the option unset, off and on. Ten cases on both CPU and M890 covered finite, zero, missing and nonfinite gradients, including multiple failures. The first failing parameter, skipped updates and final weights matched. The M890 test required the existing Torch concatenation workaround, also active in training. Without it, even the original clip operation failed on this runtime.

**Scope.** These incremental runs used a prepared installation with the trainer under test mounted from the pinned source. They are single observations per setting. Preserve the default until more seeds and longer runs confirm the benefit. Kit errors remained in all runs. The clean build, full budget and cross-device quality checks remain open.
