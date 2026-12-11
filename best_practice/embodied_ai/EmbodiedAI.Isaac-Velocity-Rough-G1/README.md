# EmbodiedAI.Isaac-Velocity-Rough-G1 M890 Training Recipe

Build a Docker image from the original SDK base and train the official IsaacLab `Isaac-Velocity-Rough-G1` task at pinned source revisions. No author workspace, prebuilt venv, or historical checkpoint is required. Training does not run cross-card probes or acceptance protocols.

The recipe name is `EmbodiedAI.Isaac-Velocity-Rough-G1`. The upstream repository remains [`isaac-sim/IsaacLab`](https://github.com/isaac-sim/IsaacLab); image and container names use lowercase `embodiedai-isaac-velocity-rough-g1`.

## Components and Changes

| Component | Pinned version / commit |
| --- | --- |
| Base image | SDK 2.2.0, Torch 2.10.0, Python 3.12, CUDA 13 |
| IsaacLab | `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` |
| Warp | `f4c57f26f1e3936a89afd283e39fcabf6d548dc7` (1.17) |
| Physics | Newton 1.6.1 / MuJoCo Warp 3.12.0 / `MJWarpSolverCfg` |
| PPO | rsl-rl-lib 5.5.1, `G1RoughPPORunnerCfg`, 24 rollout steps/environment |
| Official budget | 4096 environments, 5000 PPO updates, checkpoint interval 50 |

- Dockerfile: [`dockers/Dockerfile.EmbodiedAI.Isaac-Velocity-Rough-G1`](../../../dockers/Dockerfile.EmbodiedAI.Isaac-Velocity-Rough-G1). Build from the repository root; Ubuntu packages use the same Aliyun mirror as the SuperMimic recipe.
- Warp patch: [`EmbodiedAI.Isaac-Velocity-Rough-G1.warp117.patch`](../../../dockers/patches/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1.warp117.patch). Corrects SDK 2D nearest-neighbor texture addressing and includes the texture header revision in NVRTC cache inputs.
- Reuse [`build_warp_m890.py`](../../../dockers/embodied_ai/build_warp_m890.py) to rebuild for `sm_89` with dynamic SDK cudart/NVRTC linkage; upstream Warp wheel binaries cannot be used unchanged.
- The single `--system-site-packages` venv inherits SDK Torch and TensorBoard. Setup checks Torch's version and import path before and after installing the [runtime pins](../../../dockers/requirements/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1.runtime.txt) and [Kit pins](../../../dockers/requirements/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1.kit.txt) with `--no-deps`.
- IsaacLab stays unmodified. [`train.py`](train.py) instantiates the official rough-terrain environment and PPO runner. Embedded Kit supplies USD schemas and headless startup/shutdown; physics runs on GPU Newton/MJWarp, not PhysX. Terrain, rewards, curriculum, and PPO settings are retained.

## Prerequisites

The host requires Docker, an M890 driver, and the corresponding `/dev/alixpu*` devices. Build/setup need access to the SDK image registry, GitHub, Ubuntu packages, and Python/NVIDIA wheel services. Select one idle physical GPU through `GPU`; no card index is reserved, and existing workloads are never stopped or reconfigured.

First training use downloads the official G1 USD and its dependencies from NVIDIA's public asset service into a persistent workspace cache. For offline use, provide the same self-contained upstream G1 asset through `ROBOT_USD`; mount its directory into the container at the same path. No dataset or pretrained model is bundled.

## 1. Build the Image

Run from a clean source checkout. Do not place local environments, logs, or checkpoints in the build context.

```bash
cd /path/to/sail-train-recipes
export WORKROOT="$PWD/EmbodiedAI.Isaac-Velocity-Rough-G1_workspace"
export CONTAINER=embodiedai-isaac-velocity-rough-g1
export IMAGE=embodiedai-isaac-velocity-rough-g1:M890
export CHECKPOINT_ROOT=/cpfs/models/hm546393/EmbodiedAI.Isaac-Velocity-Rough-G1
DOCKER_BUILDKIT=1 docker build --no-cache --network=host \
  -f dockers/Dockerfile.EmbodiedAI.Isaac-Velocity-Rough-G1 -t "$IMAGE" .
```

The default base is `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.0-2.10.0-ubuntu24.04-cuda13.0-py312-20261001`, the same public SDK image as the SuperMimic recipe. The historical maintainer run used a different SDK image tag; this public base has not been rerun end-to-end for this task, and the historical results do not validate it. If unavailable, override `--build-arg BASE_IMAGE=<compatible-image>`; alternate tags are also unmeasured. The Dockerfile checks Python 3.12 and Torch 2.10.0, fetches pinned sources, and copies only repository-supplied training inputs. No `build.sh` or tar wrapper is needed.

If only the legacy builder is available, change `DOCKER_BUILDKIT=1` to `0`. Git fetches have retries and optional `--build-arg GIT_MIRROR_BASE=<trusted-mirror>`. `.gitignore` excludes the default workspace from Git, not from the Docker build context.

## 2. Create the Container and an Empty Workspace

Use a nonexistent or empty `WORKROOT`, at the same path on the host and in the container. Keep the exported variables in the same host shell. Choose unused container/workspace names; existing images, containers, and historical workspaces are not migrated automatically.

```bash
mkdir -p "$WORKROOT" "$CHECKPOINT_ROOT"
docker run -d --name "$CONTAINER" --network=host --ipc=host \
  --cap-add=IPC_LOCK --ulimit memlock=-1:-1 \
  --device=/dev/alixpu --device=/dev/alixpu_ctl \
  --device=/dev/alixpu_ppu0 --device=/dev/alixpu_ppu1 \
  --device=/dev/alixpu_ppu2 --device=/dev/alixpu_ppu3 \
  --device=/dev/alixpu_ppu4 --device=/dev/alixpu_ppu5 \
  --device=/dev/alixpu_ppu6 --device=/dev/alixpu_ppu7 \
  -v "$WORKROOT:$WORKROOT" -v "$CHECKPOINT_ROOT:$CHECKPOINT_ROOT" \
  "$IMAGE" sleep infinity
```

The training child sets `CUDA_VISIBLE_DEVICES` to the selected `GPU` and requires exactly one visible CUDA device, mapped to `cuda:0`. Mapping SDK device nodes does not start workloads on unselected cards. Keep checkpoints under `/cpfs/models/` and the checkout/workspace under `/cpfs/share/` on this host.

## 3. Set Up the Environment

```bash
docker exec -e ROOT="$WORKROOT" "$CONTAINER" \
  bash /opt/EmbodiedAI.Isaac-Velocity-Rough-G1/setup_EmbodiedAI.Isaac-Velocity-Rough-G1.sh
```

Setup copies pinned sources from the image, creates the venv, installs dependencies, rebuilds Warp, checks SDK dynamic linkage, and copies `train.py`. `OK: workspace assembled at ...` confirms assembly, not convergence. Initial Kit wheel installation and compilation can take tens of minutes on shared storage. Rerun after a network failure to reuse completed steps; do not run setup while training in that workspace.

The `/opt/EmbodiedAI.Isaac-Velocity-Rough-G1/` payload is inside the newly built container, not on the host. The named setup entry point requires an image built with this Dockerfile; editing the repository does not update an existing image or container.

## 4. Start Training

Select one idle physical GPU through `GPU`, a nonnegative device index. `GPU=6` is only the default when unset; set `GPU` to your chosen card before running the examples. Set `OMNI_KIT_ACCEPT_EULA=yes` only after reviewing and accepting NVIDIA's license terms.

```bash
export GPU="${GPU:-6}"
export OMNI_KIT_ACCEPT_EULA=yes
GPU="$GPU" bash best_practice/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1/train_EmbodiedAI.Isaac-Velocity-Rough-G1.sh
```

Defaults are `NUM_ENVS=4096`, `MAX_ITERS=5000`, and `SEED=42`. To reproduce the measured 500-update scale using the selected `GPU`:

```bash
GPU="$GPU" NUM_ENVS=4096 MAX_ITERS=500 RUN_NAME=user_effect_500 TIMEOUT=7200 \
  bash best_practice/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1/train_EmbodiedAI.Isaac-Velocity-Rough-G1.sh
```

A `NUM_ENVS=64 MAX_ITERS=10` run is only a smoke test. Use a new `RUN_NAME` for each attempt: existing logs/checkpoints are never overwritten. Preflight requires zero GPU utilization and no compute process, records baseline memory, and exits on a busy card without stopping any process.

- Logs, `progress.jsonl`, reports, and TensorBoard events: `$WORKROOT/runs/$RUN_NAME/`.
- Checkpoints: `$CHECKPOINT_ROOT/$RUN_NAME/`; fresh 500/5000-update runs end at `model_499.pt` / `model_4999.pt`.
- `result.json` separates `training_pass` from `log_clean`. Completion checks cover finite losses/parameters, actual actor/critic changes, checkpoint reload, requested update count, GPU physics, and child exit. Kit-labeled upstream warnings remain visible.

`MAX_ITERS=-1` reads the official budget. `RESUME=/path/to/model_N.pt` accepts a trusted local checkpoint visible inside the container; `MAX_ITERS` is a target, not an additional count. Resume restores the policy, optimizer, and iteration, not terrain curriculum or environment reward buffers; resumed curves can jump.

## 5. Training Results and RTX 5090 Comparison

These are independent historical experiments: a 4096-environment × 500-update M890 maintainer run, a 4096-environment × 300-update bilateral PPO comparison, and separate V2 precision / V3 simulation-throughput protocols. Do not combine their scales, statistical windows, or software stacks. The renamed Docker/setup/train workflow has not been rerun end-to-end.

### M890: 500-Iteration Training Results

Run `maintainer_effect_500`, seed 42, physical GPU 6, SDK Torch 2.10.0 / rsl-rl-lib 5.5.1, same source pins and dependencies as this recipe's training chain.

![Historical M890 training curves](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.training-curves.png)

Thin lines are 500 original observations at updates 0–499; thick lines are trailing means over at most 50 updates. Shading marks updates 450–499. Tables use unsmoothed values: early window 0–49, late window 450–499.

| Training metric | Early-window mean | Late-window mean |
| --- | ---: | ---: |
| Mean episode reward | -5.37342 | 0.70615 |
| Mean episode length (environment steps) | 44.86497 | 932.21540 |
| Linear velocity tracking reward | 0.00843 | 0.63440 |
| Angular velocity tracking reward | 0.00602 | 0.39712 |
| Terrain curriculum level | 0.34214 | 3.45192 |
| Value-function loss | 0.24744 | 0.02102 |

Reward improved by 6.07957 between windows; the final update recorded 0.90126. Reward is the runner's per-update mean over its recent completed-episode reward buffer. Episode/tracking/curriculum observations come from TensorBoard. The curve is not monotonic and some penalty terms worsened. This is single-seed training improvement, not held-out evaluation or full convergence; tracking rewards are not physical velocity errors.

### M890 / RTX 5090: Training Curves

The historical A1 protocol uses 4096 environments × 300 updates, seeds `42/1042/2042`, plus one seed-42 rerun per card. Both sides use the same frozen probe and official training-script SHA256, IsaacLab pin, Warp 1.17, Newton 1.6.1, MuJoCo Warp 3.12.0, and rsl-rl-lib 5.5.2. Actual Torch imports differ: M890 `2.13.0+v0.1.0.ppu2.2.0`, RTX 5090 `2.11.0+cu130`. This is not a comparison of this recipe's Torch 2.10.0 image.

![M890 and RTX 5090 training and tracking curves](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.rtx5090-comparison.png)

Each column is one main seed or its independent rerun. Lines connect 300 original records at updates 0–299 without smoothing or interpolation. Shading marks updates 200–299. Table values first average those 100 records per seed, then average the three main seeds equally; reruns are excluded.

| Training metric (three-seed mean) | M890 | RTX 5090 |
| --- | ---: | ---: |
| Mean episode reward | -6.100595 | -6.227123 |
| Value-function loss | 0.028283 | 0.025812 |
| Mean episode length (environment steps) | 811.0202 | 837.6337 |
| XY velocity error (m/s, lower is better) | 0.483168 | 0.469169 |
| Yaw velocity error (rad/s, lower is better) | 2.233067 | 2.279230 |

The main-seed reward difference is +0.126528 (M890 minus RTX 5090). Four-run reward envelopes, including reruns, overlap on 293/300 updates and 99/100 late-window updates; each card's main mean lies inside the other's four-run final-window envelope. M890 seed 2042 individually falls outside the RTX envelope. The four-versus-four exhaustive permutation test gives `p=38/70=0.542857`; failure to reject a difference does not prove equivalence. Both sides remain in the negative-reward region during this short comparison. These are statistical training comparisons, not bitwise trajectory agreement or converged-policy acceptance.

### M890 / RTX 5090: Simulation Precision

The independent historical V2 protocol uses 64 environments × 500 steps, three seeds × three repeats per card, identical CPU-generated actions and initial-state hashes, and pre-reset short-window trajectory statistics. The archived comparison has 27 cross-card pairs and 18 same-card pairs across both cards. Gate D compares each cross-card pair-statistic mean with `1.25 ×` the pooled same-card mean; the integer final-termination gap uses the same-card maximum envelope.

| Precision statistic | Cross-card | Same-card reference | Historical criterion |
| --- | ---: | ---: | --- |
| Mean joint-position statistic `joint_pos_mean.mean` | 0.004763474 | 0.004805892 | Cross-card mean ≤ 1.25 × same-card mean: pass |
| Final-termination count gap | 13 | 16 | Maximum-envelope test: pass |
| Gate D, including the integer criterion | 13/13 pass | — | Archived formal gate |
| Diagnostic maximum-envelope test | 5/13 pass | — | Not the formal gate |

Maximum joint-position / joint-velocity differences are 1.051115 / 29.601608 versus same-card maxima 0.804921 / 25.348577; these diagnostic exceedances are retained, not hidden by the mean-based gate. This precision result is limited to V2's paired short-window statistics, not long-horizon equality or PPO convergence. The compact data retains archived pair statistics; original trajectories were not reprocessed during this migration.

### Performance and Timing Definitions

| Experiment / performance metric | M890 | RTX 5090 | Cross-card ratio |
| --- | ---: | ---: | --- |
| 4096 environments × 500 updates: total / learning wall time | 2112.55 / 2067.71 s | No same-configuration result | Not computable |
| A1, 4096 × 300: durations for seeds 42 / 1042 / 2042 / seed-42 rerun | 1334.962 / 1274.549 / 1281.963 / 1279.385 s | 452.278 / 456.551 / 461.916 / 469.262 s | See mean below |
| A1: four-run mean duration, including rerun | 1292.715 s | 460.002 s | M890 / RTX 5090 = 2.8102× |
| A1: final-100 logged FPS, three-seed mean | 24371.4 env steps/s | 149374.6 env steps/s | RTX 5090 / M890 ≈ 6.13× |
| A1: final-100 collection time, three-seed mean | 3.945180 s/update | 0.565762 s/update | Different from total duration |
| A1: final-100 learning time, three-seed mean | 0.088410 s/update | 0.093117 s/update | Different from total duration |
| V3, 64 environments: six-segment median throughput for seeds 42 / 1042 / 2042, matched first repeats | 2337.869 / 2339.891 / 2337.947 env steps/s | 7647.857 / 7577.637 / 7613.367 env steps/s | Median paired RTX 5090 / M890 = 3.2564× |

![M890 and RTX 5090 performance curves](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.rtx5090-performance.png)

The first three panels show raw PPO timing/FPS for the three main seeds (thin lines) and their pointwise means (thick lines), without temporal smoothing. Shading marks updates 200–299. The last panel shows independent V3 measured segments, not PPO updates or synthetic seed-index curves.

- Maintainer total wall time includes child startup/shutdown; learning wall time covers `runner.learn()` and its final synchronization.
- A1 duration runs from launching the official training subprocess until it exits, including imports, environment/runner initialization, JIT, training, and shutdown. It excludes the probe's preceding fingerprint collection and subsequent metric extraction. FPS/timing table entries average the last 100 recorded updates per main seed, then average seeds; logged FPS is not total steps divided by total duration.
- V3 measures six 500-step segments after 50 warmup steps, synchronizing at segment boundaries. Actions are already on GPU; action generation, per-step synchronization/finite checks, report writes, and explicit resets are outside the measured segments. Two termination/truncation counter kernels per step remain on both sides. Each segment's rate is `64 × 500 / measured_seconds`; the reported ratio is the median of the three paired ratios, not a ratio of unrelated medians.
- V3 actual Torch imports are M890 2.10.0 and RTX 5090 2.11.0+cu130. Both sides were not frequency-locked. Thus 3.2564× is a historical software-stack simulation ratio, not controlled-clock hardware speedup or full PPO speedup. It is not interchangeable with A1's 2.8102× total-duration ratio or 6.13× late-window logged-FPS ratio.

### Data Sources and Offline Replotting

The [compact plot JSON](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.training-results.json) and [English plotting script](reports/plot_EmbodiedAI.Isaac-Velocity-Rough-G1.py) are bundled. They retain 500 selected maintainer observations, 300 original observations per bilateral run, 36 measured simulation segments, 13 precision-statistic items, source IDs, and original-source SHA256 values. No full raw logs, probes, acceptance bundles, or checkpoints are shipped.

Sources are `scene_a_workspace/runs/maintainer_effect_500/{progress.jsonl,tb}`, bilateral `cross_conv_a1_890_20261124` / `cross_conv_a1_5090_recv_20261125` archives, V3 `cross_a_890_20261124` / `cross_thr_recv_20261124`, and V2 `precision_analysis_both.json` / `tolerance_eval_5090.json`. Migration checks all selected iteration sequences and finite values, source/run identity, raw-data window statistics against the frozen A1 judgment, segment rates against measured wall times, and V2 gate counts. Offline replotting recomputes the windows, envelopes, permutation result, simulation ratios, and archived precision criteria; it does not remeasure the hardware or revalidate unavailable original trajectories.

From the repository root, use an analysis environment with `matplotlib` and `numpy`. Replotting starts neither Docker nor training and refuses to overwrite existing plot filenames.

```bash
RECIPE=best_practice/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1
python3 "$RECIPE/reports/plot_EmbodiedAI.Isaac-Velocity-Rough-G1.py" \
  --data "$RECIPE/reports/EmbodiedAI.Isaac-Velocity-Rough-G1.training-results.json" \
  --output-dir /cpfs/share/hm546393/EmbodiedAI.Isaac-Velocity-Rough-G1-replot
```

## Validation Scope

The original single-venv chain completed real smoke and 500-update training runs. The 500-update run verified all updates, finite losses/parameters, nonzero actor/critic changes, checkpoint iteration 499, and successful child/Kit exit. `log_clean=false`: the retained Kit-labeled opacity `UserWarning` and Newton shape-color `FutureWarning` did not prevent completion.

Migration validation covers shell/Python syntax, Docker `COPY` inputs, naming/path/dependency closure, and offline historical-data replotting. The new Docker build, named setup, and training entry points were not rerun end-to-end. Historical results do not establish convergence or precision acceptance for a freshly rebuilt image.

The minimal `--no-deps` environment does not have a clean global `pip check`: inherited SDK/Kit metadata reports conflicts or unused missing dependencies, and TensorDict 0.15.5 declares Torch ≥2.11 although the measured headless PPO path completed on Torch 2.10.0. Do not automatically upgrade dependencies and replace SDK Torch. Only the exercised headless training path is covered.

No development probes, watchers, source worktrees, venvs, caches, raw logs, or checkpoints are bundled. Shared build helpers are reused. Existing containers/results and unrelated recipes remain unchanged. Docker fetches pinned upstream sources with their respective licenses; see the root `LICENSE` for this repository's license.
