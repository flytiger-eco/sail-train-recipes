# Alpamayo 1.5 closed-loop Flow-GRPO on M890

Train the diffusion expert and action projections of [Alpamayo 1.5 10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) with [AlpaGym](https://github.com/NVlabs/alpagym). AlpaSim advances the vehicle, NuRec renders four cameras, and the policy samples trajectories. Cosmos RL updates the expert from the recorded SDE states and the four-second driving reward. The VLM remains frozen.

Run from the repository root. The [Alpamayo 2 Super guide](../../alpamayo2/Alpamayo2Super/README.md) covers Stage-1 SFT.

## 1. Build the image

Use an x86-64 Linux host with Docker BuildKit, the Zhenwu SDK 2.2.0 driver and access to the Flytiger image and Python package registries. Compilation runs inside Docker without devices. Allow space for parallel C++ builds and the Docker cache. The build fetches source from GitHub, GHCR, PyPI, Ubuntu and crates.io. The SDK index must provide the PPU builds of Warp and Liger listed in the [simulator](../../../../dockers/requirements/alpamayo/sim.txt) and [training](../../../../dockers/requirements/alpamayo/rl.txt) requirements.

```bash
export ENTRY=best_practice/alpamayo/alpamayo1.5/Alpamayo.AlpaGym
export BUILD=dockers/alpamayo/Alpamayo.AlpaGym
export IMAGE=alpamayo-alpagym:m890
bash "$BUILD/build.sh"
```

The [Dockerfile](../../../../dockers/Dockerfile.AlpamayoAlpaGym) uses the same SDK release as Alpamayo 2 Super. Set `BASE_IMAGE` to an equivalent local mirror if needed. The build script streams only recipe files. BuildKit reuses successful stages when a later step needs a retry.

| Target | What it builds |
|---|---|
| `m890_grpc` | NuRec, gsplat, tiny-cuda-nn, CUDA extensions, Slang compiler and shaders, LieTorch, torch-scatter, PPISP and point-cloud utilities |
| `training` | Fresh AlpaSim and AlpaGym checkouts, generated protobuf bindings, Rust utilities and separate simulator and trainer environments |
| `recipe` | Local policy plugin, replay and service entry points |
| `runtime` | Default target. Combines the training image with the source-built renderer and starts the job supervisor |

To debug a single stage, use a different tag, for example `IMAGE=alpamayo-alpagym:renderer bash "$BUILD/build.sh" m890_grpc`. The renderer is an **M890 compatibility build**. The [NuRec lock](../../../../dockers/alpamayo/Alpamayo.AlpaGym/versions.lock.json) preserves the official tiny-cuda-nn revision `9555f52`. The [M890 builder](../../../../dockers/alpamayo/Alpamayo.AlpaGym/build_m890.py) uses public revision `3daa6e5` plus a checked patch and records `official_pin_reproduced=false`. The [training lock](../../../../dockers/alpamayo/Alpamayo.AlpaGym/runtime.lock.json) lists the source revisions and patch digests. The trainer and renderer use separate Python search paths.

## 2. Prepare the inputs

Request access to [PhysicalAI Autonomous Vehicles NuRec](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) and sign in with `hf auth login` on a download host. Use Python 3, curl and the Hugging Face CLI. No account tokens go into the image. The [asset manifest](assets.json) selects five model shards, the model configuration and index, and three USDZ scenes from `sample_set/26.10_release`. The [processor helper](processor.py) retrieves eight Qwen3-VL-8B processor files without the Qwen weights.

```bash
export ASSETS="$HOME/datasets/alpagym"
python3 "$ENTRY/assets.py" "$ASSETS"
export MODEL_DIR="$ASSETS/model"
export SCENE_DIR="$ASSETS/scenes/sample_set/26.10_release"
export PROCESSOR_DIR="$ASSETS/processor"
```

The downloader checks SHA-256 for every input. For an offline machine, copy the verified tree and run `python3 "$ENTRY/assets.py" "$ASSETS" --check-only`. Existing snapshots may also be mounted by setting the three directory variables directly. Each scene must be at `$SCENE_DIR/<uuid>/<uuid>.usdz`. Keep the three scenes in a dedicated directory because the renderer enumerates all matching USDZ files.

## 3. Check the configuration without cards

```bash
export RUNS="$PWD/outputs/alpagym"
OUTPUT_DIR="$RUNS/prepare" STEPS=2 SEED=1234 bash "$ENTRY/train.sh" --prepare-only
```

The launcher mounts all inputs read-only. It verifies the checkpoint and scenes, assembles the processor and original weights in a container-local model bundle, generates fresh AlpaSim and Cosmos configs, and imports the real policy plugin and simulator. Inspect `$RUNS/prepare/job/status.json` for `prepared_only=true`. This command starts no services and performs no updates.

Cosmos may log `Failed to import VLLM Rollout` while probing optional backends. This recipe uses `alpagym_rollout`. Preparation verifies its registration and loads the processor. Check the exit code and the status file even if the optional backend warning appears.

## 4. Train and verify

Use one eight-card M890 host. Reserve cards 0, 1, 3 and 4 for policy training, 5 for rollout and 6 for NuRec. Leave 2 and 7 outside the job. The launcher uses 96 GiB of shared memory and the host PID namespace to check process ownership. The guard refuses a busy work card and stops the job if a foreign process appears. Cleanup tracks child PIDs and creation times. All six services run on the private container network. Allow at least 80 GiB of free output space per run, including the final checkpoint.

```bash
export OUTPUT_DIR="$RUNS/two-step"
STEPS=2 SEED=1234 bash "$ENTRY/train.sh"
cat "$OUTPUT_DIR/job/status.json"
cat "$OUTPUT_DIR/job/acceptance.json"
cat "$OUTPUT_DIR/job/metrics.csv"

# Optional longer run, from the original weights in a new output directory.
OUTPUT_DIR="$RUNS/ten-step" STEPS=10 SEED=2345 bash "$ENTRY/train.sh"
```

Choose a fresh output directory for each attempt. Steps range from 2 to 1,000. Each step uses four on-policy siblings, 40 decisions per sibling and 40 optimizer updates per rank. The simulator assigns consecutive session seeds beginning at `SEED`. The driver audit checks the started sessions and reports up to one additional group started during shutdown. An identical seed sequence alone cannot establish cross-device numerical agreement.

Read the exit status together with `job/status.json` and `job/acceptance.json`. A completed run has `complete=true`, an empty `remaining_owned_pids` list and `closed_loop_complete=true`. The checker verifies the renderer source, controller steps, rollout windows including the terminal observation, card assignments and four checkpoint shards. It checks FP32 action heads, BF16 frozen VLM tensors, finite FP32 Adam state and exactly `40 × STEPS` optimizer updates per rank. The CSV contains one finite report per step with loss, maximum loss, gradient norm, average reward and reward standard deviation.

If startup fails, inspect `job/runner.log`, `job/host_guard.json`, `job/services/*.log` and `job/training.log`. Worker logs are under `job/training/*/logs/logs_latest/`. A missing checkpoint, stale guard or failed worker invalidates the run. Preserve the failed directory for diagnosis.

## Reference measurements and validation scope

For a paired smoke test use the two-step command with seed 1234 on both systems. Compare the scene and processor checksums, session seeds, policy update count, simulator window and checkpoint settings before comparing rewards.

The M890 replay used the existing image with ID prefix `0d0c59690a03`. Its launch.py, run.py, assets.json and runtime.lock.json hashes matched the original branch at `4d8e5b6`. The run passed closed-loop acceptance. Each of four policy ranks reached 80 optimizer updates. The session check recorded eight requested starts plus four extra starts. Both the controller steps and the step-2 checkpoint were verified. The two mean rewards were 0.374706 and 0.331245. This test did not measure full-load performance or driving quality.

During the replay, checkpoint export retried loading a missing generation_config.json. The local Transformers default was generated from the release config while the exporter was retrying. The launcher now generates this file during preparation. Rebuild the runtime layer to include the change. The 305.08-second interval between controller reports includes this delay, so exclude it from throughput comparisons.

The earlier M890 integration image (r17, SDK 2.2.0) completed ten consecutive training steps with seed 2345, the three listed scenes, four policy ranks, one rollout worker and one renderer. The median interval between consecutive controller reports was 313.179 seconds across nine intervals, equivalent to 0.0128 training trajectories/s. The mean reward was 0.3700445 and mean gradient norm was 0.0656083. All four optimizers reached 400 updates. The earlier image used a packaged training environment. These measurements describe that run only.

The source recipe checks the same ten-step logs and checkpoint format. Report results from a fresh image separately, including its tag, seed, configuration and hardware. The checks establish completion and data integrity. They do not measure driving quality or numerical parity with another device.
