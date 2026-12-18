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
| Official budget | 4096 environments, update count from the baseline configuration, checkpoint interval 50 |

- Dockerfile: [`dockers/Dockerfile.EmbodiedAI.Isaac-Velocity-Rough-G1`](../../../dockers/Dockerfile.EmbodiedAI.Isaac-Velocity-Rough-G1). Build from the repository root; Ubuntu packages use the same Aliyun mirror as the SuperMimic recipe.
- Warp patch: [`EmbodiedAI.Isaac-Velocity-Rough-G1.warp117.patch`](../../../dockers/patches/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1.warp117.patch). Corrects SDK 2D nearest-neighbor texture addressing and includes the texture header revision in NVRTC cache inputs.
- Reuse [`build_warp_m890.py`](../../../dockers/embodied_ai/build_warp_m890.py) to rebuild for `sm_89` with dynamic SDK cudart/NVRTC linkage; upstream Warp wheel binaries cannot be used unchanged.
- The single `--system-site-packages` venv inherits SDK Torch and installs TensorBoard in the venv. Setup checks Torch's version and import path before and after installing the [runtime pins](../../../dockers/requirements/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1.runtime.txt) and [Kit pins](../../../dockers/requirements/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1.kit.txt) with `--no-deps`.
- IsaacLab stays unmodified. [`train.py`](train.py) instantiates the official rough-terrain environment and PPO runner. Embedded Kit supplies USD schemas and headless startup/shutdown; physics runs on GPU Newton/MJWarp, not PhysX. Terrain, rewards, curriculum, and PPO settings are retained.

## Prerequisites

The host requires Docker, an M890 driver, and the corresponding `/dev/alixpu*` devices. Build/setup need access to the SDK image registry, GitHub, Ubuntu packages, and Python/NVIDIA wheel services. Select one idle physical GPU through `GPU`; no card index is reserved, and existing workloads are never stopped or reconfigured.

First training use downloads the official G1 USD and its dependencies from NVIDIA's public asset service into a persistent workspace cache. To reuse a local robot asset, provide the same self-contained upstream G1 asset through `ROBOT_USD`; mount its directory into the container at the same path. No dataset or pretrained model is bundled.

## 1. Build the Image

Run from a clean source checkout. Do not place local environments, logs, or checkpoints in the build context.

```bash
cd /path/to/sail-train-recipes
export WORKROOT="$PWD/EmbodiedAI.Isaac-Velocity-Rough-G1_workspace"
export CONTAINER=embodiedai-isaac-velocity-rough-g1
export IMAGE=embodiedai-isaac-velocity-rough-g1:M890
export CHECKPOINT_ROOT=/cpfs/models/EmbodiedAI.Isaac-Velocity-Rough-G1
DOCKER_BUILDKIT=1 docker build --no-cache --network=host \
  -f dockers/Dockerfile.EmbodiedAI.Isaac-Velocity-Rough-G1 -t "$IMAGE" .
```

The default base is `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.0-2.10.0-ubuntu24.04-cuda13.0-py312-20261001`, the same public SDK image as the SuperMimic recipe. The historical maintainer run used a different SDK image tag; the default base completed short training checks using cached dependencies. The full baseline budget and an uncached build remain unverified. If unavailable, override `--build-arg BASE_IMAGE=<compatible-image>`; alternate tags are also unmeasured. The Dockerfile checks Python 3.12 and Torch 2.10.0, fetches pinned sources, and copies only repository-supplied training inputs. No `build.sh` or tar wrapper is needed.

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

Defaults are `NUM_ENVS=4096`, `MAX_ITERS=16`, and `SEED=42`. This short run checks the training path. Use `MAX_ITERS=baseline` to select the full upstream training budget explicitly. To reproduce the measured 500-update scale using the selected `GPU`:

```bash
GPU="$GPU" NUM_ENVS=4096 MAX_ITERS=500 RUN_NAME=user_effect_500 TIMEOUT=7200 \
  bash best_practice/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1/train_EmbodiedAI.Isaac-Velocity-Rough-G1.sh
```

A `NUM_ENVS=64 MAX_ITERS=10` run is only a smoke test. Use a new `RUN_NAME` for each attempt: existing logs/checkpoints are never overwritten. Preflight requires zero GPU utilization and no compute process, records baseline memory, and exits on a busy card without stopping any process.

- Logs, `progress.jsonl`, reports, and TensorBoard events: `$WORKROOT/runs/$RUN_NAME/`.
- Checkpoints: `$CHECKPOINT_ROOT/$RUN_NAME/`; a fresh 16-update run produces `model_15.pt`. Checkpoint indices start at zero.
- `result.json` separates `training_pass` from `log_clean`. Completion checks cover finite losses/parameters, actual actor/critic changes, checkpoint reload, requested update count, GPU physics, and child exit. Kit-labeled upstream warnings remain visible.

`MAX_ITERS=-1` reads the official budget. `RESUME=/path/to/model_N.pt` accepts a trusted local checkpoint visible inside the container; `MAX_ITERS` is a target, not an additional count. Resume restores the policy, optimizer, and iteration, not terrain curriculum or environment reward buffers; resumed curves can jump.

### Optional single-card optimizations

Set `COMPACT_BUFFERS=1` to reduce MJWarp scratch allocations for this specific task. The default is `0`. The compact option sets the per-world constraint capacity to 300 rows and allocates 32 contact slots per world in a shared pool. The resolved standard configuration uses 1000 rows and 300 slots. These changes leave the physics timestep, solver tolerances, iteration limits, collision detection, terrain, observations, rewards, and PPO configuration intact.

A Warp kernel records the peak contact count, peak constraint count, and overflow bits on every solver substep, including graph replay. The training process checks coverage and capacity at each update. A missing sample, saturated capacity, or contact or constraint overflow fails the run. Discard that run and repeat with `COMPACT_BUFFERS=0` and a new name. Different policies, terrains, and longer runs can require larger buffers.

Set `SPARSE_INERTIA=1` to use the sparse LDL implementation built into MuJoCo Warp for the 43-DOF G1 inertia solve. The default is `0`. During model and data construction in the training child only, the recipe lowers MJWarp's private dense block cutoff to 32 and then restores it. The code checks the package version and realized factor layout. Use the pinned release and revalidate after upgrades. This option retains the Newton contact solver, timestep, iteration limits, and tolerances. A different factorization changes floating-point operation order.

Set `MESH_QUERY=1` to change the launch dimensions of Newton's tiled terrain BVH queries and triangle contact tests. The default is `0`. The new schedule uses 32 threads per query tile, 4096 tile blocks and 128 threads per triangle contact block. The recipe checks the original schedule and Newton version before changing this environment's collision pipeline and requesting a fresh graph capture. It uses private Newton and IsaacLab APIs. Revalidate after upgrading either package. Keep the option off to restore the original launch sizes.

After setup, use the same idle device and the same mounted paths for each run. Use a fresh shell without a resume checkpoint.

```bash
NAME=EmbodiedAI.Isaac-Velocity-Rough-G1
RECIPE=best_practice/embodied_ai/$NAME
PAIR="g1_$(date +%Y%m%d_%H%M%S)"
export GPU NUM_ENVS=4096 MAX_ITERS=16 SEED=42
RUN_NAME="${PAIR}_standard" MESH_QUERY=0 SPARSE_INERTIA=0 COMPACT_BUFFERS=0 bash "$RECIPE/train_$NAME.sh"
RUN_NAME="${PAIR}_compact" MESH_QUERY=0 SPARSE_INERTIA=0 COMPACT_BUFFERS=1 bash "$RECIPE/train_$NAME.sh"
RUN_NAME="${PAIR}_sparse" MESH_QUERY=0 SPARSE_INERTIA=1 COMPACT_BUFFERS=1 bash "$RECIPE/train_$NAME.sh"
RUN_NAME="${PAIR}_mesh" MESH_QUERY=1 SPARSE_INERTIA=1 COMPACT_BUFFERS=1 bash "$RECIPE/train_$NAME.sh"
python3 "$RECIPE/reports/compare_short_runs.py" \
  "$WORKROOT/runs/${PAIR}_standard" "$WORKROOT/runs/${PAIR}_compact" --sparse "$WORKROOT/runs/${PAIR}_sparse" \
  --mesh "$WORKROOT/runs/${PAIR}_mesh"
```

#### Single-card check

The [cross-task performance log](../performance/README.md) separates the short training rates from the SDK cache experiment. Reusing compiled kernels mainly reduced startup time.

![Short single-card training runs](reports/single-card-throughput.png)

The [per-update timing data](reports/short-check.csv) cover zero-based updates 3 through 14, inclusive. The comparison excludes startup, the first three updates, and the last update used for synchronized diagnostics in the first two runs. Throughput equals 98,304 environment steps per update divided by mean collection plus learning time. The short runs used the same physical M890 in separate containers with the SDK-based environment, seed 42, and 4096 worlds.

| Run | Collection (s/update) | Learning (s/update) | Environment steps/s | Share of baseline |
| --- | ---: | ---: | ---: | ---: |
| Standard | 3.4529 | 0.0854 | 27,782 | 16.82% |
| Compact | 3.1409 | 0.0853 | 30,470 | 18.45% |
| Compact repeat | 3.1382 | 0.0847 | 30,502 | 18.46% |
| Compact + sparse LDL | 2.4761 | 0.0873 | 38,350 | 23.22% |
| Compact + sparse LDL repeat | 2.4735 | 0.0843 | 38,432 | 23.26% |
| Compact + LDL + mesh | 2.1238 | 0.0880 | 44,446 | 26.91% |
| Compact + LDL + mesh repeat | 2.1166 | 0.0808 | 44,737 | 27.08% |
| Archived baseline | — | — | 165,194 | 100% |

The baseline comes from the archived main seed-42 run over the same update indices. It used different Torch and RSL-RL builds. Compare the last two M890 runs with compact + sparse LDL to isolate the scheduling change. The first pair used diagnostic instrumentation on the last update. The compact repeat and all runs with sparse LDL used the packaged training scripts for their respective modes, mounted into the prepared container environment. All runs verified the final checkpoint and process exit. Each monitored run covered 3072 substeps with no overflow.


#### Short training checks

The two runs with compact buffers, sparse LDL and mesh scheduling achieved 44,591 environment steps/s on one M890, up 60.50% from standard and 16.15% from compact + sparse LDL. This reaches 26.99% of the historical baseline (165,194 steps/s). The baseline used different Torch and RSL-RL builds. This comparison includes software differences.

Each run used 4096 environments, seed 42 and 24 steps per rollout. The rate pools the total steps and total collection plus learning time for update indices 3 through 14. Average wall time for 16 updates decreased from 190.23 s to 165.41 s (13.0% shorter), including startup, compilation, checkpointing and shutdown. These runs used fresh containers on the same physical device with an existing SDK environment and asset cache.

Both new runs passed checkpoint reload and clean process exit. Each monitored 3072 solver substeps. Peak usage across the two runs reached 24,717 of 131,072 contact slots and 113 of 300 constraint rows, with no overflow. Kit classified two warnings about USD opacity and Newton shape colors as errors. The logs retain both entries.

| Run | Wall time (s) | Reward | Episode steps | XY error (m/s) | Yaw error (rad/s) | Value loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 190.23 | -5.8337 | 40.73 | 1.2686 | 6.0773 | 0.5307 |
| Compact | 180.62 | -5.8625 | 41.09 | 1.2659 | 6.0821 | 0.5413 |
| Compact repeat | 180.22 | -5.8375 | 40.58 | 1.2669 | 6.0690 | 0.5176 |
| Compact + sparse LDL | 168.52 | -5.8458 | 40.95 | 1.2691 | 6.0556 | 0.5284 |
| Compact + sparse LDL repeat | 168.54 | -5.8181 | 40.62 | 1.2651 | 6.0582 | 0.5065 |
| Compact + LDL + mesh | 166.98 | -5.8365 | 40.55 | 1.2680 | 6.0685 | 0.4979 |
| Compact + LDL + mesh repeat | 163.85 | -5.8273 | 40.17 | 1.2692 | 6.0503 | 0.5349 |

Each training metric is the mean of the 12 logged values in the timing window. These short runs use one seed. Episodes still end early. The measurements do not establish equivalence of trained policies or long-run convergence.

#### Mesh collision checks

The [collision timings](reports/mesh-timing.csv) use fixed simulation states at control steps 3, 22 and 48 of separate probes. The sorted multiset of shape and triangle identifiers matched exactly in all three query samples (52,527, 60,606 and 49,668 entries). The median query time decreased from 3.59–3.91 ms to 0.54–0.55 ms. The complete collision pipeline took 7.75–9.28 ms with the original schedule, 4.64–5.92 ms with just the query change and 2.88–3.69 ms with both launch changes. Query and collision timings are separate graph replay measurements. The former uses four batches of ten replays and the latter three batches of six.

| Control step | Candidates | Original query (ms) | Tuned query (ms) | Original collisions (ms) | Query only (ms) | Both changes (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 52,527 | 3.784 | 0.538 | 8.681 | 5.413 | 3.380 |
| 22 | 60,606 | 3.913 | 0.542 | 9.283 | 5.917 | 3.695 |
| 48 | 49,668 | 3.592 | 0.547 | 7.750 | 4.639 | 2.880 |

The [contact comparisons](reports/mesh-contacts.csv) include six repetitions at each of three states. Each compares a reference call with a repeat of the original schedule (`native`) and a call using the new schedule (`mesh`). The set of colliding shape pairs matched every time. The reducer may select different points. The mean exact multiset overlap for shape IDs, body-frame points and normals was 98.78% for original repeats and 98.65% for the new schedule, normalized by the larger contact count.

For each contact, the diagnostic searches both ways for the closest two-point record on the same shape pair in six-dimensional position space. Matches can be many-to-one. It reports the larger of the two point distances and the normal angle for that match. The table shows the largest value for each metric across 18 comparisons per schedule.

| Schedule | Absolute contact count change | Position p99 (mm) | Position p99.9 (mm) | Position max (mm) | Normal p99 (deg) | Normal max (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original repeat | 33 | 0 | 0.000941 | 28.16 | 0.000142 | 42.33 |
| New schedule | 34 | 0 | 0.002714 | 28.16 | 0.000147 | 42.33 |

The matching candidate sets do not guarantee identical final contacts. Rare point and normal differences occurred even on repeated original calls. Validate task-specific contact sensitivity before enabling the option for longer runs.

#### Inertia solve accuracy

The [isolated solver measurements](reports/inertia-check.csv) use identical single-precision inputs from the second and twentieth control steps of a separate G1 run. Each step provided 4096 inertia systems and 4096 implicit integration systems. Each timing is the median of five batches of 16 graph replays after three warmup calls. The dense solve took 2.49 ms per batch of 4096 systems and sparse LDL took 0.73 to 0.74 ms.

The reference is an independent double-precision CPU solve of the same matrices and right-hand sides. The largest per-system relative L2 solution errors were 2.16e-6 for dense Cholesky and 1.69e-6 for sparse LDL. The maximum relative difference between the two single-precision outputs was 2.48e-6. This check covers sampled linear systems only. Policy quality needs separate multi-seed evaluation.

## 5. Historical training and baseline comparison

These are independent historical experiments: a 4096-environment × 500-update M890 maintainer run, a 4096-environment × 300-update bilateral PPO comparison, and separate V2 precision / V3 simulation-throughput protocols. Do not combine their scales, statistical windows, or software stacks. See Validation Scope for separate short checks using the current workflow.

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

### M890 / baseline: Training Curves

The historical A1 protocol uses 4096 environments × 300 updates, seeds `42/1042/2042`, plus one seed-42 rerun per card. Both sides use the same frozen probe and official training-script SHA256, IsaacLab pin, Warp 1.17, Newton 1.6.1, MuJoCo Warp 3.12.0, and rsl-rl-lib 5.5.2. Actual Torch imports differ: M890 `2.13.0+v0.1.0.ppu2.2.0`, baseline `2.11.0+cu130`. This is not a comparison of this recipe's Torch 2.10.0 image.

![M890 and baseline training and tracking curves](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.baseline-comparison.png)

Each column is one main seed or its independent rerun. Lines connect 300 original records at updates 0–299 without smoothing or interpolation. Shading marks updates 200–299. Table values first average those 100 records per seed, then average the three main seeds equally; reruns are excluded.

| Training metric (three-seed mean) | M890 | baseline |
| --- | ---: | ---: |
| Mean episode reward | -6.100595 | -6.227123 |
| Value-function loss | 0.028283 | 0.025812 |
| Mean episode length (environment steps) | 811.0202 | 837.6337 |
| XY velocity error (m/s, lower is better) | 0.483168 | 0.469169 |
| Yaw velocity error (rad/s, lower is better) | 2.233067 | 2.279230 |

The main-seed reward difference is +0.126528 (M890 minus baseline). Four-run reward envelopes, including reruns, overlap on 293/300 updates and 99/100 late-window updates; each card's main mean lies inside the other's four-run final-window envelope. M890 seed 2042 individually falls outside the baseline envelope. The four-versus-four exhaustive permutation test gives `p=38/70=0.542857`; failure to reject a difference does not prove equivalence. Both sides remain in the negative-reward region during this short comparison. These are statistical training comparisons, not bitwise trajectory agreement or converged-policy acceptance.

### M890 / baseline: Simulation Precision

The independent historical V2 protocol uses 64 environments × 500 steps, three seeds × three repeats per card, identical CPU-generated actions and initial-state hashes, and pre-reset short-window trajectory statistics. The archived comparison has 27 cross-card pairs and 18 same-card pairs across both cards. Gate D compares each cross-card pair-statistic mean with `1.25 ×` the pooled same-card mean; the integer final-termination gap uses the same-card maximum envelope.

| Precision statistic | Cross-card | Same-card reference | Historical criterion |
| --- | ---: | ---: | --- |
| Mean joint-position statistic `joint_pos_mean.mean` | 0.004763474 | 0.004805892 | Cross-card mean ≤ 1.25 × same-card mean: pass |
| Final-termination count gap | 13 | 16 | Maximum-envelope test: pass |
| Gate D, including the integer criterion | 13/13 pass | — | Archived formal gate |
| Diagnostic maximum-envelope test | 5/13 pass | — | Not the formal gate |

Maximum joint-position / joint-velocity differences are 1.051115 / 29.601608 versus same-card maxima 0.804921 / 25.348577; these diagnostic exceedances are retained, not hidden by the mean-based gate. This precision result is limited to V2's paired short-window statistics, not long-horizon equality or PPO convergence. The compact data retains archived pair statistics; original trajectories were not reprocessed during this migration.

### Performance and Timing Definitions

| Experiment / performance metric | M890 | baseline | Cross-card ratio |
| --- | ---: | ---: | --- |
| 4096 environments × 500 updates: total / learning wall time | 2112.55 / 2067.71 s | No same-configuration result | Not computable |
| A1, 4096 × 300: durations for seeds 42 / 1042 / 2042 / seed-42 rerun | 1334.962 / 1274.549 / 1281.963 / 1279.385 s | 452.278 / 456.551 / 461.916 / 469.262 s | See mean below |
| A1: four-run mean duration, including rerun | 1292.715 s | 460.002 s | M890 / baseline = 2.8102× |
| A1: final-100 logged FPS, three-seed mean | 24371.4 env steps/s | 149374.6 env steps/s | baseline / M890 ≈ 6.13× |
| A1: final-100 collection time, three-seed mean | 3.945180 s/update | 0.565762 s/update | Different from total duration |
| A1: final-100 learning time, three-seed mean | 0.088410 s/update | 0.093117 s/update | Different from total duration |
| V3, 64 environments: six-segment median throughput for seeds 42 / 1042 / 2042, matched first repeats | 2337.869 / 2339.891 / 2337.947 env steps/s | 7647.857 / 7577.637 / 7613.367 env steps/s | Median paired baseline / M890 = 3.2564× |

![M890 and baseline performance curves](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.baseline-performance.png)

The first three panels show raw PPO timing/FPS for the three main seeds (thin lines) and their pointwise means (thick lines), without temporal smoothing. Shading marks updates 200–299. The last panel shows independent V3 measured segments, not PPO updates or synthetic seed-index curves.

- Maintainer total wall time includes child startup/shutdown; learning wall time covers `runner.learn()` and its final synchronization.
- A1 duration runs from launching the official training subprocess until it exits, including imports, environment/runner initialization, JIT, training, and shutdown. It excludes the probe's preceding fingerprint collection and subsequent metric extraction. FPS/timing table entries average the last 100 recorded updates per main seed, then average seeds; logged FPS is not total steps divided by total duration.
- V3 measures six 500-step segments after 50 warmup steps, synchronizing at segment boundaries. Actions are already on GPU; action generation, per-step synchronization/finite checks, report writes, and explicit resets are outside the measured segments. Two termination/truncation counter kernels per step remain on both sides. Each segment's rate is `64 × 500 / measured_seconds`; the reported ratio is the median of the three paired ratios, not a ratio of unrelated medians.
- V3 actual Torch imports are M890 2.10.0 and baseline 2.11.0+cu130. Both sides were not frequency-locked. Thus 3.2564× is a historical software-stack simulation ratio, not controlled-clock hardware speedup or full PPO speedup. It is not interchangeable with A1's 2.8102× total-duration ratio or 6.13× late-window logged-FPS ratio.

### Data Sources and Offline Replotting

The [gzip-compressed plot JSON](reports/EmbodiedAI.Isaac-Velocity-Rough-G1.training-results.json.gz) and [English plotting script](reports/plot_EmbodiedAI.Isaac-Velocity-Rough-G1.py) are bundled. They retain 500 selected maintainer observations, 300 original observations per bilateral run, 36 measured simulation segments, 13 precision-statistic items, source IDs, and original-source SHA256 values. No full raw logs, probes, acceptance bundles, or checkpoints are shipped.

The label `baseline` identifies the reference system. Archive names below and in the data are aliases. All numeric samples and source checksums are preserved. Sources are `scene_a_workspace/runs/maintainer_effect_500/{progress.jsonl,tb}`, bilateral `cross_conv_a1_890_20261124` / `cross_conv_a1_baseline_recv_20261125` archives, V3 `cross_a_890_20261124` / `cross_thr_recv_20261124`, and V2 `precision_analysis_both.json` / `tolerance_eval_baseline.json`. Migration checks all selected iteration sequences and finite values, source/run identity, raw-data window statistics against the frozen A1 judgment, segment rates against measured wall times, and V2 gate counts. Offline replotting recomputes the windows, envelopes, permutation result, simulation ratios, and archived precision criteria; it does not remeasure the hardware or revalidate unavailable original trajectories.

From the repository root, use an analysis environment with `matplotlib` and `numpy`. Replotting starts neither Docker nor training and refuses to overwrite existing plot filenames.

```bash
RECIPE=best_practice/embodied_ai/EmbodiedAI.Isaac-Velocity-Rough-G1
python3 "$RECIPE/reports/plot_EmbodiedAI.Isaac-Velocity-Rough-G1.py" \
  --data "$RECIPE/reports/EmbodiedAI.Isaac-Velocity-Rough-G1.training-results.json.gz" \
  --output-dir /tmp/EmbodiedAI.Isaac-Velocity-Rough-G1-replot
```

## Validation Scope

The original single-venv chain completed real smoke and 500-update training runs. The 500-update run verified all updates, finite losses/parameters, nonzero actor/critic changes, checkpoint iteration 499, and successful child/Kit exit. `log_clean=false`: the retained Kit-labeled opacity `UserWarning` and Newton shape-color `FutureWarning` did not prevent completion.

Migration validation covers shell/Python syntax, Docker `COPY` inputs, naming/path/dependency closure, and offline historical-data replotting. On 2026-12-16, a rebuilt image and fresh workspace completed 10 PPO updates with 64 environments on one M890. The test used a pinned Git mirror, cached wheels, a local G1 USD and network access for scene resources. Checkpoint reload and shutdown passed. Kit classified two Newton warnings as errors, so `log_clean=false`. Full `pip check` still reports dependency conflicts. Historical results do not establish convergence or precision acceptance for a freshly rebuilt image.

The minimal `--no-deps` environment does not have a clean global `pip check`: inherited SDK/Kit metadata reports conflicts or unused missing dependencies, and TensorDict 0.15.5 declares Torch ≥2.11 although the measured headless PPO path completed on Torch 2.10.0. Do not automatically upgrade dependencies and replace SDK Torch. Only the exercised headless training path is covered.

No development probes, watchers, source worktrees, venvs, caches, raw logs, or checkpoints are bundled. Shared build helpers are reused. Existing containers/results and unrelated recipes remain unchanged. Docker fetches pinned upstream sources with their respective licenses; see the root `LICENSE` for this repository's license.
