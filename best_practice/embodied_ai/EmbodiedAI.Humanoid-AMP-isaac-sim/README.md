# EmbodiedAI.Humanoid-AMP-isaac-sim M890 Training Recipe

IsaacLab's official Humanoid AMP-Walk task on a single Zhenwu M890: a 28-joint humanoid learns walking from a reference motion. The physics backend remains `PhysxCfg`, not Newton. This is a state-only task; cameras and RTX rendering are not required. Follow the SAIL workflow: Dockerfile → docker run → docker exec setup → host-side train.

This recipe has been copied into the SAIL directory structure. The results in Section 5 are historical measurements, not a new end-to-end acceptance run of the migrated files. The full-budget historical run completed, but its composite walking-effect gate did not pass.

## Components and Changes

| Component | Pinned version / change and purpose |
| --- | --- |
| Base image | SAIL SDK 2.2.0, Torch 2.10.0, Python 3.12, CUDA 13; inherit Torch and the PPU SDK without reinstalling them |
| IsaacLab | `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`; clean upstream source and official AMP configuration |
| PhysX | `4f5f47733d72bc0966af6b1e469eb76acbae7d69`, PhysX 5.9.1 / Kit 110.3; rebuild the GPU solver, Kit plugins, and corresponding bindings with the PPU toolchain |
| Warp | `f4c57f26f1e3936a89afd283e39fcabf6d548dc7`, Warp 1.17; `sm_89`, dynamic cudart/NVRTC, MathDx disabled |
| Training | skrl 2.1.2 AMP; policy, value, and discriminator networks; full budget: 4096 environments × 80000 sampling steps |
| PhysX patch | CCCL header paths, CUDA 13 context API, and shutdown-time static Python object lifetime; English comments with unchanged patch logic |
| Drive compatibility | Copy both knees' and elbows' `X` drive parameters to `angular` in a session layer; require all 56 positive/negative joint responses before training |
| Kit host | Isolated Kit 110.3 with a network-resolved extension closure; do not mix in a different pip Isaac Sim runtime |
| Shutdown | Release telemetry hooks before native Kit shutdown; no skipped shutdown or acceptance of 139 / -11 |
| Downloads | Verify complete pinned Git trees; PyPI mirror fallback with SHA checks; exact Packman Range, ETag/object identity, and official installer checks |

Repository files:
- [Dockerfile](../../../dockers/Dockerfile.EmbodiedAI.Humanoid-AMP-isaac-sim)
- [PhysX patch](../../../dockers/patches/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim.physx591.patch) and [Warp patch](../../../dockers/patches/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim.warp117.patch)
- [Pinned runtime requirements](../../../dockers/requirements/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim.runtime.txt)
- [Build, download, and runtime helpers](../../../dockers/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim/)
- [Setup entry](./setup_EmbodiedAI.Humanoid-AMP-isaac-sim.sh) and [host training entry](./train_EmbodiedAI.Humanoid-AMP-isaac-sim.sh)

The payload contains no historical source checkout, venv, Packman/Kit cache, compiled PhysX solver, or checkpoint. The official `humanoid_walk.npz` is acquired with the pinned IsaacLab source; no external dataset or pretrained model is needed. The SHA-pinned `probe_kit_gpu.py` supplies the humanoid physics, drive, and short-update runtime. All delivered files, including patches and nested drivers, are English. Model paths use this run's `MODEL_ROOT`, not an author's directory. The driver manifest and runtime probe lock identify the delivered copies.

### PhysX Build and Dependency Boundaries

- Docker build fetches and patches pinned upstream sources. Fresh-workspace setup runs `configure → build --target all → stage` with `/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc` to build the PhysX solver and Kit plugins. It does not copy a previously compiled solver from the author's workspace.
- Torch, the PPU SDK/compiler, and system runtime libraries come from the base image. This is not a source build of every platform component.
- Packman downloads Kit 110.3, Carbonite, USD, and `usd_ext_physics` dependencies from official sources. These include prebuilt host libraries and schema libraries/bindings. GL development headers/sysroot are supplied in the payload. `warp-clang.so` comes from the installed wheel; `warp.so` is rebuilt during setup.
- A fresh `ROOT` does not borrow a prior workspace's solver, venv, or download cache. Serial retries may reuse this same workspace's completed steps; ordinary Docker layer caching is also allowed. `--no-cache` reruns recipe layers, not a source rebuild of the base image.

## Prerequisites

The host needs Docker, the M890 driver and `/dev/alixpu*` devices, and access to the base-image registry, GitHub, PyPI metadata/mirrors, NVIDIA Packman, and Omniverse extension registries. Supply `BASE_IMAGE` explicitly: an accessible SAIL SDK 2.2.0 image with Torch 2.10.0, Ubuntu 24.04, CUDA 13, and Python 3.12. No registry address or replacement image is assumed; equivalence to the historical environment requires fresh acceptance. Allow sufficient shared-disk space; 100 GiB of free headroom is a recommendation, not a measured peak.

Use only an explicitly selected idle host card. There is no default host index and no fixed excluded card. The container exposes only the selected card; the host entry verifies its UUID and runtime helpers reject busy cards before each child process. Do not stop other workloads or change drivers, proxies, or system libraries. The user must explicitly accept the Kit EULA for runtime execution; image build does not accept it.

## 1. Build the Image

Set `REPO_ROOT` to your SAIL checkout, `WORK_BASE` to an existing writable directory outside that checkout, and `BASE_IMAGE` to the compatible SDK image you can access. These values are intentionally blank below. Use absolute paths without whitespace; keep the training workspace outside the Docker build context. Docker build fetches the explicitly supplied base image.

```bash
export REPO_ROOT=  # Fill in your SAIL repository checkout
export WORK_BASE=  # Fill in an existing writable workspace parent outside the checkout
export BASE_IMAGE=  # Fill in an accessible compatible SAIL SDK image reference
: "${REPO_ROOT:?Set REPO_ROOT first}"
: "${WORK_BASE:?Set WORK_BASE first}"
: "${BASE_IMAGE:?Set a compatible SAIL SDK 2.2.0 base image first}"
cd "$REPO_ROOT" || exit 1
export NAME=EmbodiedAI.Humanoid-AMP-isaac-sim
export IMAGE=embodiedai-humanoid-amp-isaac-sim:M890-fresh
DOCKER_BUILDKIT=0 docker build --network=host --build-arg BASE_IMAGE="$BASE_IMAGE" \
  -f "dockers/Dockerfile.$NAME" -t "$IMAGE" .
```

For an optional trusted Git mirror, add `--build-arg GIT_MIRROR_BASE="$GIT_MIRROR_BASE"` to the build command. The base URL must serve `PhysX.git`, `IsaacLab.git`, and `warp.git` and support shallow fetches by commit. Use a URL without credentials because the image retains it. The helper checks the pinned commit, Git objects, index tree and clean checkout. Leave the argument unset for the default download path.

Initial complete-source acquisition may take time. Normal layer caching is allowed; add `--no-cache` only to rerun recipe layers. Dockerfile/COPY input changes require a new build and a new container. The image prepares sources and helpers; Warp/PhysX compilation happens in setup.

## 2. Create the Container and an Empty Workspace

Run all commands in the same host terminal. Set `WORK_BASE` as above, then fill in `PPU` with a currently idle host index. It has no default or fixed exclusion. The platform storage roots `/cpfs/models` and `/cpfs/datasets` must exist; these are shared platform mounts, not personal directories. Use a new workspace; do not move an active one.

```bash
export NAME=EmbodiedAI.Humanoid-AMP-isaac-sim
export IMAGE=embodiedai-humanoid-amp-isaac-sim:M890-fresh
export PPU=  # Fill in an idle host card index; no default or fixed exclusion
STAMP=$(date +%Y%m%dT%H%M%S)
export CONTAINER=humanoid-amp-user-$STAMP
: "${WORK_BASE:?Set an existing workspace parent outside the checkout}"
export WORKROOT="$WORK_BASE/humanoid_amp_$STAMP"

(
  set -euo pipefail
  : "${PPU:?Fill in the host index after export PPU= first}"
  [[ "$PPU" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'FAIL: Card index must be a non-negative integer'; exit 1; }
  [[ "$WORK_BASE" = /* && "$WORK_BASE" != / && "$WORK_BASE" != *[[:space:]]* && -d "$WORK_BASE" ]] || { echo 'FAIL: WORK_BASE must be an existing absolute directory without whitespace'; exit 1; }
  [[ -d /cpfs/models && -d /cpfs/datasets ]] || { echo 'FAIL: Platform model and dataset roots must exist'; exit 1; }
  ppu-smi -i "$PPU" --query-ppu=uuid,memory.used,utilization.ppu --format=csv,noheader,nounits
  APPS=$(ppu-smi -i "$PPU" --query-compute-apps=pid --format=csv,noheader,nounits)
  UTIL=$(ppu-smi -i "$PPU" --query-ppu=utilization.ppu --format=csv,noheader,nounits)
  [[ -z "$APPS" && "$UTIL" =~ ^[[:space:]]*0[[:space:]]*$ ]] || { echo 'FAIL: Target card is busy; refusing to preempt it'; exit 1; }
  mkdir "$WORKROOT"
  docker run -d --name "$CONTAINER" --network=host \
    --device /dev/alixpu --device /dev/alixpu_ctl --device "/dev/alixpu_ppu$PPU" \
    -e ROOT="$WORKROOT" -e HOME="$WORKROOT/home" \
    -v "$WORKROOT:$WORKROOT" -v /cpfs/models:/cpfs/models -v /cpfs/datasets:/cpfs/datasets \
    "$IMAGE" sleep infinity
)
```

`Up` / `sleep infinity` means only that the container is alive. `PPU` is the selected host index; a single-card container normally renumbers it to 0. `CONTAINER_PPU` defaults to 0 only as a container-local index and can be overridden. Neither it nor the process-local `cuda:0` fixes the host selection to card 0. UUID checks establish the actual correspondence.

The host entry does not query a fixed reserved card or pass a reserved UUID. Python helpers retain an optional `--reserved-ppu-uuid` compatibility argument; when omitted, it excludes no card. Public management queries use `ppu-smi --query-ppu` / `utilization.ppu`. UUIDs may still start with `GPU-`; compare them unchanged. SDK APIs such as `torch.cuda`, `CUDA_VISIBLE_DEVICES`, frozen filenames, and historical JSON fields retain their original identifiers.

## 3. Set Up the Environment

```bash
if docker exec -e ROOT="$WORKROOT" "$CONTAINER" \
  bash "/opt/$NAME/setup_$NAME.sh" > "$WORKROOT/setup.log" 2>&1; then
  echo 'setup exit code=0'
else
  SETUP_RC=$?
  echo "setup failed: exit code=$SETUP_RC; inspect $WORKROOT/setup.log"
fi
```

Do not continue after failure. Inspect the log from another host terminal using `tail -f "$WORKROOT/setup.log"` after restoring `WORKROOT`. Setup duration depends on downloads and compilation; a quiet log alone does not establish a hang.

Setup copies image sources into `ROOT`, creates a `--system-site-packages` venv, installs pinned dependencies with `--no-deps`, downloads Packman/Kit packages, rebuilds Warp and PhysX, stages isolated extensions, and unpacks host libraries. It checks both Torch 2.10.0 and the actual import path to reject venv shadowing.

Require exit code 0 and the completion marker `OK: build assembly complete`. Setup generates `$WORKROOT/ppu_work/physx_amp_20261120/customer/env.sh`; Kit dependency closure and AMP execution are not yet accepted at this stage. After a network failure, retain logs/parts and retry setup serially in the same workspace, never concurrently. Packman allows 10800 seconds per package and 14400 seconds per pull process, with a 300-second no-new-byte stop. A quiet log alone is not proof of a hang.

## 4. Start Training

Only after explicitly accepting the Kit EULA for this run, execute from the SAIL repository root:

```bash
export OMNI_KIT_ACCEPT_EULA=yes
PPU="$PPU" MODE=verify RUN_NAME=first_verify \
  bash "best_practice/embodied_ai/$NAME/train_$NAME.sh" > "$WORKROOT/verify.log" 2>&1
```

**Retry after a loop provider mismatch.** If the SDK registry fails to sync, Kit may fetch `omni.kit.loop-isaac` instead of the required `omni.kit.loop-default`. Check `verify/deps/kit.log` and the assertion in `verify/hostdeps/stdout.log`. Once the previous run has exited, the following recovery applies only to the indicated Kit build with the official default 0.2.2 package already downloaded in this workspace. It preserves the fallback package outside the scanned directory and adds a versioned link. A registry connection is still needed to resolve extensions. Use a new run name.

```bash
(
  set -eu
  amp="$WORKROOT/ppu_work/physx_amp_20261120"
  cache="$amp/kit_registry_cache/v2"
  loop="$cache/omni.kit.loop-default-e49e152307f5eefd"
  fallback="$cache/omni.kit.loop-isaac-1.6.0+110.1.2.lx64.r.cp312"
  link="$amp/kit_ext_cache/omni.kit.loop-default-0.2.2"
  test -f "$loop/config/extension.toml"
  test -d "$fallback"
  test ! -e "$link" && test ! -L "$link" || exit 1
  mkdir -p "$amp/kit_ext_cache"
  backup=$(mktemp -d "$WORKROOT/loop-backup.XXXXXX")
  mv "$fallback" "$backup/"
  ln -s "$loop" "$link"
  PPU="$PPU" MODE=verify RUN_NAME=default_verify \
    bash "best_practice/embodied_ai/$NAME/train_$NAME.sh" > "$WORKROOT/default_verify.log" 2>&1
)
```

Short validation runs the extension closure, an independent host-library control without Torch/PhysX, and two real AMP update runs. Each training child uses 2 environments × 32 steps, 2 AMP updates, and 24 optimizer steps. It checks finite gradients, changes in all three networks, exact checkpoint reload, and normal shutdown. Continue only after exit code 0 and `training_gate_pass=true` in the verify summary.

Full-budget training and held-out evaluation:

```bash
PPU="$PPU" MODE=effect RUN_NAME=amp_full NUM_ENVS=4096 TRAIN_STEPS=80000 TIMEOUT=28800 \
  GATE_SUMMARY="$WORKROOT/runs/first_verify/verify/summary.json" \
  bash "best_practice/embodied_ai/$NAME/train_$NAME.sh" > "$WORKROOT/train.log" 2>&1
```

The host script defaults to 4096 environments, 80000 steps, seed 42, and a 14400-second timeout. The command increases `TIMEOUT` to 28800 seconds (8 hours per child, not a completion guarantee). This entry does not implement checkpoint resume. If a run stops early, retain its logs, use a new `RUN_NAME`, and start from scratch. An incomplete run is not successful training.

When `GATE_SUMMARY` is omitted, the entry first runs a new short validation. The gate must belong to the same `ROOT` and match the current runtime adapter SHA; after changing image helpers, rebuild/create/setup and regenerate verification rather than reusing an old gate.

Full training retains the official `[1024, 512]` networks, FP32, learning rate `5e-5`, 16-step rollouts, 6 epochs, 2 minibatches, reward configuration, and motion/replay capacities of 200000/1000000. It then evaluates both the untrained baseline and trained checkpoint on seeds 1001/1002/1003, each with 16 environments × 300 steps.

An optional `NUM_ENVS=4096 TRAIN_STEPS=32 RUN_NAME=capacity` effect run checks capacity, updates, and evaluation wiring, not full-budget walking quality. Use a unique `RUN_NAME` for every verification, capacity run, full run, and retry; existing output directories are not overwritten. A custom `MODEL_ROOT` must likewise be unique per run.

Outputs:
- Logs, audits, trajectories, and summaries: `$WORKROOT/runs/<RUN_NAME>/{verify,effect}/`.
- Default model root: `/cpfs/models/$NAME/<WORKROOT directory name>/<RUN_NAME>`; full-run checkpoints are `<MODEL_ROOT>/effect/train/{untrained.pt,trained.pt}`. Summaries record the actual paths and hashes.
- Override `MODEL_ROOT` with your own unique per-run directory under `/cpfs/models` when invoking the host entry. The model storage mount must include it.
- Data remains under `/cpfs/datasets`; code and other artifacts stay under your selected `WORKROOT`.

A new terminal must restore `REPO_ROOT`, `WORK_BASE`, `BASE_IMAGE`, `NAME`, `IMAGE`, `PPU`, `CONTAINER`, `WORKROOT`, and EULA variables. Host entry edits are read on each invocation, but changes to image helpers/setup do not update an existing image or container automatically.

## 5. Training Results

### Historical Full-Budget Run: r12

The following figures come from the completed historical run `effect_20261210T084557555455Z`, not from a new run of the migrated recipe. The [results snapshot](./reports/EmbodiedAI.Humanoid-AMP-isaac-sim.training-results.json.gz) contains overall/per-seed measurements, artifact names, checkpoint hashes, and all gate outcomes.

#### Recorded Training Curves

![Historical full-budget AMP policy, value, and discriminator losses](./reports/training-losses.png)

All recorded AMP updates from the baseline run are shown. Pale lines are raw losses; dark lines are trailing 100-update means. These are actual training records, not reconstructed rewards or proof of convergence.

#### Measured Walking Effects

![Historical untrained versus trained walking evaluation, including failed gates](./reports/walking-evaluation.png)

The figure includes both improvements and failed local tracking-error gates. It summarizes 48 first episodes per checkpoint across three held-out seeds.

![Historical recorded root motion for all evaluation environments](./reports/recorded-motion.png)

The motion figure plots saved root positions from all 16 environments per seed, sampled every 10 steps and filtered by the saved alive mask. No post-reset motion is included. These are recorded trajectory plots, not robot screenshots: the state-only run did not capture camera frames.

[Compressed plot data](./reports/visualization-data.json.gz) and the [asset hash manifest](./reports/visualization-assets.json) accompany the figures. To regenerate them from the included measurements, use an existing Python environment with NumPy and Matplotlib; no PPU, checkpoint, original workspace, or retraining is required:

```bash
python3 "best_practice/embodied_ai/$NAME/reports/plot_training_results.py"
```

| Training / evaluation item | Measured configuration or result |
| --- | --- |
| Hardware / task | Single Zhenwu M890; official Humanoid AMP-Walk with PhysX |
| Training budget | 4096 environments × 80000 sampling steps; seed 42 |
| Completed updates | Baseline budget of five thousand AMP updates / 60,000 optimizer steps |
| Training child elapsed time | 8204.536 seconds (136.74 minutes), including initialization, drive audits, training, and shutdown; not pure training throughput |
| Parameter / checkpoint audit | All three networks updated; exact checkpoint reload passed |
| Process / shutdown | Parent and all 7 train/evaluation children exited 0; native shutdown returned 0 |
| Runtime classification | All 7 children: `qualified_pass=true`, `strict_pass=false` |
| Held-out evaluation | Seeds 1001/1002/1003; 16 environments per seed; 300 steps at 1/30 second; 48 first episodes per checkpoint |
| Evaluation controls | Identical initial states/reference start times; deterministic mean actions; networks and preprocessors unchanged; no post-reset episode mixing |

The baseline is the same run's untrained checkpoint. Values below are means across 48 first episodes; lower tracking errors are better.

| External walking metric | Untrained baseline | Trained |
| --- | ---: | ---: |
| Falls / episodes | 48 / 48 | 0 / 48 |
| Mean survival fraction | 4.08% | 99.67% |
| Mean survival time (s) | 0.4076 | 9.9667 |
| Mean forward speed (m/s) | 1.4117 | 1.4359 |
| Forward speed after the first second (m/s) | N/A: no valid window | 1.4458 |
| Velocity error (m/s) | 1.8325 | 1.6325 |
| Joint-position RMSE (rad) | 0.3923 | 0.4468 |
| Root-relative key-body RMSE (m) | 0.8044 | 0.4764 |

The trained policy had no falls in these 48 evaluations and sustained forward motion. Velocity error improved by **10.91%**, below the preset 20% reduction gate. Joint RMSE did not improve and failed the 10% reduction gate; the majority-held-out-seeds joint/velocity improvement gate also failed. Therefore **`effect_evaluated=true`, `effect_verified=false`**. Successful execution is not full walking-effect acceptance, and these are local external gates, not an official IsaacLab convergence standard.

The baseline's stored post-first-second speed is 0 because no valid samples exist, not evidence of standing still. Trained survival is 299/300 steps under the episode limit. Baseline and trained episode lengths differ, so aggregate tracking errors are not an equal-duration pose comparison. Alignment selects the nearest real reference frame by joint posture and computes velocity/key-body errors against that same frame; it does not establish unseen-motion generalization.

Evidence identities:
- Historical run: `effect_20261210T084557555455Z`; original summary artifact: `summary.json`.
- Source summary SHA256: `01d470400a22ec31a5b5aae54e2fb6e786e08c02bbcb10d13fe44fb3225899cb`.
- Baseline checkpoint SHA256: `36a76fe4876af234286e0c7c1ec8565d22ca151e813b6cf4f7563ed33ced6f27`.
- Trained checkpoint SHA256: `d8466b11f744efa4dd72cce81de655a16334a0f65e8560ed2de8dc3a1cf53ad4`.
- Artifact names in the snapshot identify historical evidence; they are not download links. Weights and large raw logs are not included. The plot data and figures are self-contained.

### Current Recipe Status

The [single-card comparison](../performance/README.md) leaves full AMP training pending until a matching baseline run covers the complete training child. A 32-step capacity check covers two AMP updates and 24 optimizer steps. Its timing would exclude most of the required training.

Fresh Docker build, setup, and full-training acceptance of the current delivered files remain outstanding, including the explicitly supplied base image. The historical results and figures do not certify this version. No M890-versus-baseline training-speed comparison is claimed.

Delivered drivers have distinct byte identities after English translation and removal of personal model paths. The runtime probe SHA256 is `9c0f4c5f9520461f399e68ebf90004254ed5202719e392f1bde52f5bbf4bc93a`; its runtime lock and driver manifest are synchronized. Physics/training logic and pinned upstream versions are unchanged. The Warp texture-header cache-revision mechanism remains enabled.

### Network forward replay

![Three trials of the AMP forward passes on both systems](../performance/amp-forward.png)

This diagnostic times the policy mean, value and discriminator logit together. Each batch has 4,096 rows. The [trial data](../performance/pairs.csv) exclude motion loading, normalization, physics, action sampling, gradient computation and optimizer updates. The training entry point is unchanged.

| FP32 timing | baseline | M890 |
| --- | ---: | ---: |
| Eager mean / p95 (ms) | 0.4383 / 0.4413 | 0.3705 / 0.3727 |
| Captured mean / p95 (ms) | 0.4022 / 0.4050 | 0.3638 / 0.3657 |
| Mean latency reduction | 8.24% | 1.80% |
| One-time capture (ms) | 13.071 | 1.201 |

To repeat the comparison, use the same checkpoint from the 32-step capacity check on both devices. Its SHA-256 was `e152867414ccac5eb06440fc2d3d668667ea07b1d7f737edab8aca876e883a20`. The benchmark inputs and checkpoint are external to the recipe.

1. Sample 16,384 rows from the official 154-frame `humanoid_walk.npz` with seed 42, the task motion loader, reference-motion function and training joint order. Apply the saved running scalers once. Use 81 features for the policy and value networks and 162 for the discriminator.
2. Verify the three FP32 networks against the skrl 2.1.2 CPU model outputs. Each network uses hidden widths 1,024 and 512 with ReLU. Transfer identical weights and four input batches to each system. Disable TF32 and gradients. The baseline used Torch 2.11 and M890 used Torch 2.10.
3. Warm up 16 times and capture once. Rotate batches in fixed buffers outside the timer. Alternate execution order and synchronize after each call. In each of three trials retain the last 100 of 120 paired timings. Check the outputs for all four batches.

All 491,520 values matched exactly between eager and captured execution on each system. Maximum absolute differences across systems were 1.103e-6 for the policy, 2.504e-6 for value and 2.027e-6 for the discriminator. CPU and cross-device comparisons passed with `rtol=1e-4` and `atol=1e-5`. A full training comparison still needs matched runs and walking metrics.

## Validation Scope

- Offline delivery checks cover English text and image metadata, personal-path removal, relative links, image/data hashes, original measured loss/trajectory data, shell syntax, Python semantics, driver identities, and pinned-source patch roundtrips. Only explicit model-path substitutions and probe identities differ beyond translation; XML dependencies and non-comment patch logic remain unchanged. These checks are not fresh build/setup/training acceptance.
- Build, setup, actual parameter updates, exact checkpoint reload, normal shutdown, and walking effects are separate acceptance items.
- `qualified_pass=true` allows only one exact upstream protobuf duplicate-registration diagnostic, independently reproduced in the same run's host-only control with matching identities for all five vendor libraries. `strict_pass` still requires zero error lines; original logs are retained.
- `effect_evaluated=true` means independent measurement completed; `effect_verified` reports all preset external gates. Do not lower gates or change rewards to label a failing result as accepted.
- The official task reward is constant 1 with task reward weight 0 and style reward weight 2; discriminator self-scores do not substitute for external walking measurements.
- These results concern one official reference motion and held-out seeds, not unseen motions, cross-card numerical equivalence, or RTX rendering. Historical measurements do not certify the newly migrated image.
