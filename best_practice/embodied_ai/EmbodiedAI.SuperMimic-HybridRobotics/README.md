# EmbodiedAI.SuperMimic-HybridRobotics M890 Training Recipe

Train a G1 humanoid to track a reference motion with [HybridRobotics SuperMimic](https://github.com/HybridRobotics/supermimic). The [default build](#1-build-the-image) uses PyTorch 2.10.0 and includes the standing clip. The [optional replay workflow](replay/README.md) also supports user-supplied walking, turning and jumping clips. The upstream task ID is `SuperMimic-GenCoord-G1`.

## Single-device walking results

The [walking study](reports/walking/README.md) used separate PyTorch 2.13.0 runtimes on both platforms, direct policy updates and 4,096 environments. With BF16 autocast disabled in the dynamics network and imagined actor, M890 reached **5,820 steady steps/s** versus **5,505 on baseline** (+5.72%). Including the first sample and learning block, M890 took longer over this training budget. These measurements apply to the study configuration only.

![Single-device training rates and paired walking errors](reports/walking/comparison.png)

M890 completed 359/384 starts against 370/384 on baseline with BF16 disabled. On the same starts completed by both policies, M890 had larger endpoint errors for both seeds in this configuration. With BF16 enabled, M890 had smaller errors against archived baseline runs. Two training seeds leave tracking equivalence open.

## Four-motion comparison

The [original comparison](reports/four-motions/README.md) used the standard evaluator. With training seed 42, both policies completed 191 of 192 held-out turns. On held-out jumps they completed 156 and 179 starts respectively (M890 and baseline). Results varied across training seeds. See the [optional launcher](replay/README.md) for the standard protocol.

![Four motions on single devices with a common replay evaluator](reports/four-motions/comparison.png)

**Completion can hide horizontal drift.** In the [held-out walk across evaluators](reports/four-motions/README.md#walking-across-evaluators), the M890-trained policy finished more starts on the new M890 host (186/192 versus 177/192). On the 157 starts that finished in all six runs, it advanced 2.144 m on average versus 3.397 m for the baseline policy. The target was 4.166 m. The [fixed-order replay](reports/four-motions/README.md#fixed-order-policy-comparison) and [observation test](reports/four-motions/README.md#horizontal-tracking) are separate diagnostics.

## Components and Changes

| Component | Pinned version / commit |
| --- | --- |
| Base image | SAIL SDK 2.2.0, Torch 2.10.0, Python 3.12, CUDA 13 |
| Warp | `f4c57f26f1e3936a89afd283e39fcabf6d548dc7` (1.17) |
| mjlab_research | `6ea3e574b08605b79a290a6d464a812a26acd6fd` |
| SuperMimic | `698ea39bc901d8fe733b3c8621df3199d241f7e4` |
| Simulation overlay | mujoco-core 4.0.1, mujoco-warp 4.0.1 |

- Dockerfile: [`dockers/Dockerfile.EmbodiedAI.SuperMimic-HybridRobotics`](../../../dockers/Dockerfile.EmbodiedAI.SuperMimic-HybridRobotics). Build from the repository root.
- Warp patch: [`EmbodiedAI.SuperMimic-HybridRobotics.warp117.patch`](../../../dockers/patches/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics.warp117.patch). Fixes SDK 2D nearest-neighbor texture addressing and includes the texture header revision in NVRTC cache inputs.
- [`build_warp_m890.py`](../../../dockers/embodied_ai/build_warp_m890.py) rebuilds for `sm_89` and checks dynamic linkage to the SDK runtime/NVRTC. The upstream wheel binaries must be replaced. Development acceptance scripts are not included.
- Keep the mjlab_research and SuperMimic worktrees clean. Use `PYTHONPATH` to import the research sources rather than the identically named PyPI mjlab wheel. Run directly from source, without editable installation, using the matching Python 3.12 dependency set.
- [`EmbodiedAI.SuperMimic-HybridRobotics.runtime.txt`](../../../dockers/requirements/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics.runtime.txt) pins runtime and transitive dependencies. All wheels are installed with `--no-deps` to prevent upstream metadata from reinstalling Torch.
- The `--system-site-packages` venv inherits Torch from the image. Setup checks its version and actual import path before and after installation; it does not download or reinstall Torch. Install viser separately from the pinned SDK wheel.
- `assets/stand_motion.npz` is the only bundled training input (approximately 143 KiB), with its original data and SHA256 preserved. No external dataset or pretrained weights are included. The default training entry point covers standing. The optional comparison requires separate dynamic clips.

## Prerequisites

The host requires Docker, an M890 driver, and the corresponding `/dev/alixpu*` devices. Build and setup require access to the FlyTiger image / wheel services, GitHub, official PyPI metadata, and public wheel mirrors. Git downloads support retries and fallback remotes; the 900-second limit applies to each fetch, not the entire build.

Public wheels default to the USTC mirror with eight exact HTTP Range workers, then fall back to other mirrors and the official source. Full package sizes and SHA256 values are checked against official metadata. Retries after HTTP 429 or timeouts do not indicate installation success; check the exit code and final `OK` message.

## 1. Build the Image

Run from a clean source checkout. Do not place local environments, logs, or checkpoints in the build context.

```bash
cd /path/to/sail-train-recipes
export WORKROOT="$PWD/EmbodiedAI.SuperMimic-HybridRobotics_workspace"
export CONTAINER=embodiedai-supermimic-hybridrobotics
export IMAGE=embodiedai-supermimic-hybridrobotics:M890
DOCKER_BUILDKIT=1 docker build --no-cache --network=host \
  -f dockers/Dockerfile.EmbodiedAI.SuperMimic-HybridRobotics -t "$IMAGE" .
```

The Dockerfile uses the same public base image as the Cosmos3 recipe in this repository. If the tag is unavailable in your registry, override it with `--build-arg BASE_IMAGE=<compatible-image>`. The build checks Python 3.12 and Torch 2.10.0. The M890 build used the locally available default image, a pinned Git mirror and cached wheels.

If only the legacy builder is available, change `DOCKER_BUILDKIT=1` to `0`. No recipe-specific build filter is provided; rebuild from a clean source copy. `.gitignore` excludes the default workspace, venv, and common training artifacts from Git, but neither filters the Docker build context nor deletes training results.

## 2. Create the Container and an Empty Workspace

For initial setup, use a nonexistent or empty `WORKROOT` with the same path on the host and in the container. Do not move an existing directory while installation or training is active.

```bash
mkdir -p "$WORKROOT"
docker run -d --name "$CONTAINER" --network=host --ipc=host \
  --cap-add=IPC_LOCK --ulimit memlock=-1:-1 \
  --device=/dev/alixpu --device=/dev/alixpu_ctl \
  --device=/dev/alixpu_ppu0 --device=/dev/alixpu_ppu1 \
  --device=/dev/alixpu_ppu2 --device=/dev/alixpu_ppu3 \
  --device=/dev/alixpu_ppu4 --device=/dev/alixpu_ppu5 \
  --device=/dev/alixpu_ppu6 --device=/dev/alixpu_ppu7 \
  -v "$WORKROOT:$WORKROOT" "$IMAGE" sleep infinity
```

## 3. Set Up the Environment

```bash
docker exec -e ROOT="$WORKROOT" "$CONTAINER" \
  bash /opt/EmbodiedAI.SuperMimic-HybridRobotics/setup_EmbodiedAI.SuperMimic-HybridRobotics.sh
```

Setup copies the sources from the image, creates the venv, installs pinned wheels, rebuilds Warp, installs the simulation overlay, and copies only the motion input with checksum verification. `OK: workspace assembled at ...` confirms assembly, not training convergence or successful standing behavior. Rerun the same command after a network failure to resume downloads. Setup does not automatically uninstall an existing venv's Torch that shadows the system installation.

Add `-e EMBODIEDAI_SUPERMIMIC_DOWNLOAD_MIRROR=tencent -e EMBODIEDAI_SUPERMIMIC_DOWNLOAD_WORKERS=4` to `docker exec` to adjust downloads. Mirror options are `ustc`, `aliyun`, `tencent`, and `tuna`; the worker count must be 1–16.

## 4. Start Training

Ensure the selected card is not used by another training job. This recipe does not stop other services.

```bash
GPU=7 bash best_practice/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics/train_EmbodiedAI.SuperMimic-HybridRobotics.sh
```

Defaults are `NUM_ENVS=4096`, `MAX_ITERS=baseline`, and `GPU=0`, with W&B offline. The entry point sets the source search paths and working directory, then checks the training sources, venv, and motion input before launch. Example overrides:

```bash
GPU=7 NUM_ENVS=64 MAX_ITERS=801 RUN_NAME=learning_check \
  bash best_practice/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics/train_EmbodiedAI.SuperMimic-HybridRobotics.sh
```

`MAX_ITERS=20` is only a smoke test and does not trigger a learning update. With 64 environments, 801 iterations check the learning path, not full-scale convergence. The first launch includes Warp JIT overhead.

For a 64-environment learning check, expect 51,264 collected transitions after 801 iterations. Look for positive values of both `WM Learning time` and `Policy Learning time` in the same logging windows. The default standing motion assigns all 64 slots to motion tracking, so the velocity encoder can remain unchanged. To check learning independently, copy `actor.pt`, `critic.pt` and `world_model.pt` after the first save completes and before the next save overwrites them. Compare the motion encoder, decoder, critic and dynamics weight matrices against the final files. Normalization statistics can change during collection alone.

Both setup and training default to `$WORKROOT/ppu_work/customer_scope`. Motion input and overlays are placed in `$WORKROOT/ppu_work/EmbodiedAI.SuperMimic-HybridRobotics/`. If you override `SCOPE`, use the same value in setup's `docker exec -e SCOPE=...` and the host-side training invocation.

The renamed entry points, image payload directory, and default workspace require an image built and set up with this Dockerfile. Repository edits do not update existing images or containers or migrate previous workspaces. The legacy workspace ignore rule is retained only to prevent accidental commits of historical artifacts.

The official entry point writes logs and model checkpoints to:

```text
$WORKROOT/ppu_work/customer_scope/supermimic/logs/SuperMimic-GenCoord-G1/<timestamp>/
```

`SAVE_INTERVAL` defaults to `max(1, MAX_ITERS - 1)`. Set `GPU` to a single nonnegative index. Set a positive environment count and save interval. Use a positive iteration count or the default baseline budget of five thousand sampling iterations. The pinned official training entry point controls checkpoint saving; this wrapper does not delete checkpoints or old logs.

### Policy graph and reference motion

See the [policy profile and reference cache experiment](../performance/policy.md) for paired graph timings and accuracy checks. The optional overlay precomputes fixed reference poses and velocities. The default recipe continues to evaluate them on demand.

![Policy replay and reference motion timings](../performance/policy.png)

### Compilation cache experiment

![Historical learning phases and separate short process times](../performance/supermimic.png)

The left panel uses the historical 1,024-environment runs described below. The right panel measures a separate standing-motion test with 64 environments, 801 iterations and save interval 800. Each side ran once with empty compilation caches and once with the same caches reused in a new isolated container.

| System | Process, empty → reused | Logged phases, empty → reused |
| --- | ---: | ---: |
| baseline | 308.93 → 145.40 s | 33.81 → 34.69 s |
| M890 | 531.88 → 120.00 s | 477.67 → 101.12 s |

M890 process time fell **77.4%**. The first combined world-model and policy learning window went from 361.47 to 10.70 s. Policy learning still took 53.31 s in the fourth window. The process timer starts inside Docker just before Python and stops at container exit. The logged column sums collection and both learning times. Imports and filesystem delays were substantial on baseline. Use the longer historical runs for throughput comparisons.

To try this on M890, create a private host directory outside `WORKROOT` with `mkdir -p "$CACHE/warp" "$CACHE/rtc"` after setting `CACHE` to a fresh absolute path. Add these arguments to the container creation command before the image name.

```bash
-v "$CACHE/warp:/reuse/warp" -e WARP_CACHE_PATH=/reuse/warp \
-v "$CACHE/rtc:/usr/local/PPU_SDK/rtccache" \
```

Use the learning check in section 4 with `SAVE_INTERVAL=800`. Repeat it with a unique run name and the same prepared workspace and cache directories in a new container. Keep the device, driver, SDK, image, packages, task and inputs fixed. Use fresh directories after a change. The reference used Warp and driver cache paths. No training source, simulation settings or precision flags changed between trials.

Each of the four trials collected 51,264 transitions with five positive learning windows. Dynamics, actor and critic weights changed. All checkpoints reloaded strictly and ran 32 steps with finite actions and rewards. The [trial records](../performance/cache.csv) include solver and line-search limits, which occurred in every trial. Local checkpoint checks passed with W&B offline. Remote artifact logging was unavailable.

Both systems used the same training entry and motion file, Warp 1.17.0 and different Torch builds (baseline 2.13, M890 2.10). The four training runs above used the default unset environment seed. Cache order, host load and stochastic variation can affect results. A single pair per system cannot demonstrate training equivalence or convergence.

Set `SUPERMIMIC_ENV_SEED=42` on the training command in section 4 to pass `--env.seed 42` to the upstream entry point. Omitting the variable preserves the original command. A fixed seed does not guarantee deterministic simulation.

#### Matching the training seed on M890

The unset-seed runs started with different weights. In the first three-seed evaluation the mean step reward fell from 0.04786 to 0.04210. That comparison alone cannot isolate the cache effect.

With environment seed 42, all 102 tensors in the initial actor, critic and world model checkpoints matched exactly. Process time fell from **531.73 to 116.23 s** (78.1%). Both runs completed the same 51,264 transitions and five learning windows. Only 30 of the 102 final tensors were identical.

For each [evaluation](../performance/rollouts.csv), reload the final checkpoint, reset 64 environments with seeds 42, 1337 and 2026 in sequence, and run 128 steps per seed. Check all initial full-state observations, actions, rewards and subsequent states. Initial observations matched across trials. Each trial below covers 24,576 transitions. A repeated evaluation of one checkpoint measures replay variation only.

| Training cache | Mean step reward | Episode endings |
| --- | ---: | ---: |
| Empty | 0.043436 | 511 |
| Reused | 0.044097 | 500 |
| Reused, same checkpoint replayed | 0.044160 | 508 |

The seed-matched comparison showed no drop in mean reward over these short rollouts. Individual episodes and weights diverged. Keep the cache optional until repeated training seeds and longer standing evaluations confirm the result.

[Paired data and timing definitions](../performance/README.md)

## 5. Training evidence

The [walking report](reports/walking/README.md) covers matched PyTorch versions, steady training throughput and endpoint errors. The [four-motion report](reports/four-motions/README.md) covers the broader motion set and replay variability.

<details>
<summary>Archived standing runs and offline plots</summary>

The following are two independent historical experiments: M890 training with 4096 environments × the baseline iteration budget, and a three-seed M890 / baseline comparison with 1024 environments × 300 iterations. Their scales and statistical windows differ and must not be combined. Neither is a new measurement of this recipe's Torch 2.10.0 image.

### M890: Baseline Training Results

The task is `SuperMimic-GenCoord-G1`, the motion input is `stand_motion.npz`, and the archived run alias is `g1_4096_baseline`. The log contains 500 records, one every 10 sampling iterations, covering iterations 0–4990. The last recorded cumulative environment-step count is 20,443,136; this is an observation, not a count inferred from the configuration.

![Historical M890 training curves](reports/EmbodiedAI.SuperMimic-HybridRobotics.training-curves.png)

Thin lines show raw logged values; thick lines show trailing averages over 20 log points (200 sampling iterations). The shaded region is the final 10% window. Loss and gradient-norm panels use logarithmic y-axes. The table uses unsmoothed logs: the early window is `0 ≤ iteration < 500`, and the late window is `4500 ≤ iteration ≤ 4990`. Missing fields are not filled with zeros; the listed metrics have 48–49 valid early points and 50 late points.

| Training metric | Early-window mean | Late-window mean |
| --- | ---: | ---: |
| Mean episode reward `Mean reward` | 2.2467 | 45.8246 |
| Mean episode length `Mean episode length` | 51.5648 | 500.0000 |
| Policy reward `Policy/reward` | 2.263818 | 14.482142 |
| State loss `Loss/state` | 0.052853 | 0.001012 |
| Joint velocity loss `Loss/joint_vel` | 0.234331 | 0.007654 |
| Body position error `Metrics/motion/error_body_pos` | 0.321882 | 0.058822 |
| Joint position error `Metrics/motion/error_joint_pos` | 2.113804 | 0.375206 |

Relative to the early window, late-window state loss decreased by **98.09%** and body position error by **81.73%**. All 50 late-window logged episode-length means are 500. These observations show improvements in reward, loss, and tracking error on the training motion, but do not replace independent policy playback, standing success-rate evaluation, or unseen-motion generalization tests.

### M890 / baseline: Training Curves

The historical short-run protocol uses 1024 environments × 300 iterations, `log_interval=10`, seeds `42/1337/2026`, eager execution, environment motion sampling `external`, and historical Torch 2.13 PPU / CUDA builds. Original per-seed captures are available on both sides; the previous summary-only presentation omitted this evidence. The recorded runner configuration still lists its default `sampling_mode=return`; the frozen probe overrides the environment motion command to `external` before construction.

![M890 and baseline per-seed training curves](reports/EmbodiedAI.SuperMimic-HybridRobotics.baseline-comparison.png)

Each column is one seed. Blue is M890; orange is baseline. The x-axis is sampling iteration, derived as `log_it × 10`, not seed index or wall time. Each run contains 30 log rows at iterations 0–290. Lines connect original logged values without smoothing or interpolating missing records: state loss and policy reward first appear at iteration 10 for all seeds; episode reward and episode length first appear at iteration 20 for seeds 42 and 2026, and iteration 30 for seed 1337 on both cards. State loss uses a logarithmic y-axis; shading marks the last 50% window (iterations 150–290). These short-run trajectories are not a baseline-iteration cross-card convergence test.

The table below uses the mean of the final 15 log rows per seed, then averages the three seeds equally.

| Metric (three-seed mean) | M890 | baseline | M890 relative to baseline |
| --- | ---: | ---: | ---: |
| State loss `Loss/state` (lower is better) | 0.051239 | 0.050976 | +0.52% |
| Mean episode reward `Train/mean_reward` | 2.249249 | 2.228903 | +0.91% |
| Mean episode length `Train/mean_episode_length` | 48.180667 | 47.932000 | +0.52% |
| Policy reward `Policy/reward` | 1.829238 | 1.771132 | +3.28% |

Relative differences are `100 × (M890 / baseline − 1)`. Positive values indicate a higher metric, not necessarily a better result. These are observed short-window metric differences, not speedups or evidence of complete cross-card numerical agreement or behavioral acceptance.

### Performance and Timing Definitions

| Experiment / performance metric | M890 | baseline | Cross-card difference |
| --- | ---: | ---: | --- |
| 4096 environments × the baseline iteration budget: late-window environment throughput, mean ± population standard deviation | 6794.8 ± 31.7 steps/s | No same-configuration result provided | Not computable |
| Same run: late-window throughput range | 6720–6829 steps/s | Not provided | Not computable |
| Same run: accumulated training time in the last log | 00:53:42 | Not provided | Not computable |
| 1024 environments × 300 iterations: measured durations for seeds 42 / 1337 / 2026 | 132.8 / 129.3 / 127.9 s | 176.8 / 176.4 / 183.1 s | See mean below |
| Same short runs: three-seed mean duration | 130.0 s | 178.8 s | M890 duration −27.28% |
| Same short runs: final-50% logged throughput, three-seed mean | 5544.0 steps/s | 9355.0 steps/s | baseline / M890 = 1.69× |
| Same short runs: final-50% collection time, three-seed mean | 0.5154 s/log interval | 0.4632 s/log interval | M890 +11.27% |
| Same short runs: final-50% world-model learning time, three-seed mean | 0.2280 s/log interval | 0.1417 s/log interval | M890 +60.93% |
| Same short runs: final-50% policy learning time, three-seed mean | 1.1035 s/log interval | 0.4936 s/log interval | M890 +123.58% |

![M890 and baseline logged throughput and timing curves](reports/EmbodiedAI.SuperMimic-HybridRobotics.baseline-performance.png)

Thin lines show each seed; thick lines show the three-seed mean at each sampling iteration, without temporal smoothing. Shading marks iterations 150–290. Performance table values first average each seed's 15 final log rows, then average the seeds equally. Throughput is the arithmetic mean of recorded FPS, not total steps divided by total time.

- Long-run `Steps per second` divides environment steps by collection, world-model learning, and policy-learning time combined. `Time elapsed` accumulates those times; it is not container end-to-end wall time and cannot estimate the full deployment duration.
- Short-run timing starts before dependency imports and ends when `runner.run()` returns, including environment and runner initialization. It excludes subsequent weight summaries and report writing and differs from the long-run Logger timing definition.
- The long-run dependency listing contains both Torch `2.10.0+v0.2.0.ppu2.2.0` and `2.13.0+v0.1.0.ppu2.2.0`; the actual `torch.__file__` was not saved. Its throughput therefore cannot be attributed to this recipe's Torch 2.10.0 image.
- baseline's observed final-window throughput is 1.69× M890's in this historical protocol, while its whole short-run duration is longer. These measure different windows: imports, initialization, and first-learning startup affect wall time; the late window excludes startup. The wall-time ratio must not be described as steady-state hardware speedup. These are historical software-stack measurements, not results for this recipe's current image.

### Data Sources and Offline Replotting

The [compressed plot JSON](reports/EmbodiedAI.SuperMimic-HybridRobotics.training-results.json.gz) and [plotting script](reports/plot_EmbodiedAI.SuperMimic-HybridRobotics.py) are bundled. The v2 JSON retains the 500 long-run log points plus 30 original cross-card records per seed per card (180 total), selected training/performance metrics, per-seed durations, shared runner settings, window statistics, and original-source SHA256 values. Full original logs, probes, weight fingerprints, and checkpoints are not bundled. The long-run source ID is `offline-run-20261209_130429-iqt00opp/output.log`; cross-card records use the archived aliases for the `env_f_precision_890_s*.json` and `env_f_precision_baseline_s*.json` captures. Each capture is checked against its original `SHA256SUMS`, and its recomputed final-window training means are checked against the historical protocol summary before plotting.

From the repository root, run the following in an analysis environment with `matplotlib` and `numpy`. Replotting is offline and starts neither Docker nor training. The output directory must not contain the same plot filenames; the script refuses to overwrite existing files.

```bash
RECIPE=best_practice/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics
python3 "$RECIPE/reports/plot_EmbodiedAI.SuperMimic-HybridRobotics.py" \
  --data "$RECIPE/reports/EmbodiedAI.SuperMimic-HybridRobotics.training-results.json.gz" \
  --output-dir /tmp/EmbodiedAI.SuperMimic-HybridRobotics-replot
```

</details>

## Validation Scope

Release preparation includes script syntax, pinned-input SHA256, path and dependency closure, launch arguments, offline tool tests, and plots generated from historical evidence. On 2026-12-16, a fresh M890 build and setup passed a 64-environment, one-iteration checkpoint test. A separate run with dependencies added to its virtual environment completed 801 sampling iterations and updated actor, critic and world model tensors. Solver and line-search iteration limits were reached during that run. Full `pip check` still reports conflicts, including the viser requirement for rich below 15. Historical metric improvements do not establish convergence or standing acceptance for this image.

Development precision probes, complete historical protocol summaries, watchers, acceptance READMEs, venvs, source worktrees, caches, raw logs, and checkpoints are not bundled. Plot JSON retains only the necessary source verification values. Docker fetches the upstream repositories at pinned commits, preserving their respective licenses. See the root `LICENSE` for this repository's license.
