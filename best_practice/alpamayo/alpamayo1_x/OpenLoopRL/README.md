# Open-loop GRPO for R1 and 1.5

This wrapper selects the [NVIDIA single-node Cosmos-RL example](https://github.com/NVlabs/alpamayo-recipes/tree/3676cab55a1ea8f33cd0629b3dbe2d235b04e0f6/recipes/alpamayo1_x_rl) for discrete action tokens. It keeps the original policy and rollout topology, copies the TOML into a new run directory and uses console logging. Plan for four policy cards and one rollout card with at least 80 GB each.

Use the upstream setup and data preparation instructions at revision `3676cab`. The environment needs Python 3.12, Cosmos-RL `747d1bd`, PyTorch 2.8, Transformers 4.57.1, FlashAttention, Redis server and CLI, and vLLM 0.11.0. On M890 use matching SDK packages. The SDK 2.2.0 vLLM 0.11.0 builds target CUDA compatibility 12.8 or 12.9. The SFT image uses 13.0. Keep the environments separate.

Reserve an eight-card node. Cosmos-RL at this pin rejects exactly five visible cards even though only five are assigned. Provide the SDK NCCL wrapper at the path expected by Cosmos-RL. In a fresh container, if the directory is absent, create `nvidia/nccl` under torch's site-packages and link its `lib` to `/usr/local/pccl/nccl_wrapper/lib`. For offline runs mount the Cosmos-Reason2-8B processor at `$ALPAMAYO_WORKSPACE/nvidia/Cosmos-Reason2-8B`. The dataset configuration refers to this model ID separately from the converted policy.

For R1 add `--r1` to every invocation. This writes a run-local copy of the entry point selecting `alpamayo1_rvla_rl_pai` so the processor omits camera IDs and frame numbers. The upstream default includes them for 1.5.

Convert each release with `scripts/convert_release_config_to_training.py` using the upstream guide. Select `--alpamayo-model nvidia/Alpamayo-R1-10B` for R1. Keep the original weights mounted at their conversion paths if referenced by symlinks. For motion reward use the 16-clip PAI mini index from chunk 3116.

```bash
entry=$PWD/best_practice/alpamayo/alpamayo1_x/OpenLoopRL/train.py
args=(--source "${ALPAMAYO_WORKSPACE:?}" --model "${ALPAMAYO_MODEL_DIR:?}")
python "$entry" "${args[@]}" --pai "${ALPAMAYO_PAI_LOCAL_DIR:?}" --run "$PWD/check" --prepare-only
python "$entry" "${args[@]}" --pai "$ALPAMAYO_PAI_LOCAL_DIR" --run "$PWD/motion"
python "$entry" "${args[@]}" --pai "${ALPAMAYO_PAI_REASONING_LOCAL_DIR:?}" \
  --judge "${GRADER_DIR:?}" --run "$PWD/reasoning"
```

The last command requires the separately prepared reasoning clips, `clip_index_reasoning_mini.parquet` and a local Lingo-Judge grader. Use a new path per launch. This reward variant has no measurements here.

Ensure the model folder contains `generation_config.json` from the VLM processor specified in the upstream conversion command. An incomplete offline processor can pass model loading and later cause repeated rollout initialization failures. The tested R1 conversion used Qwen3-VL-8B-Instruct processor files with generation settings from Cosmos-Reason2-8B. Use the same files on both hosts.

## Reusing a local SDK image

The example below expects a local SDK 2.2.0 PyTorch 2.8 image with Redis, the Cosmos-RL CLI, the upstream Python dependencies and a matching PPU vLLM 0.11.0 wheel installed. The test used an existing Cosmos-RL environment on a CUDA 12.9 compatibility image, with the vendor vLLM wheel installed over the base's 0.10.2 version. If using a mounted environment, check that the CLI shebang resolves inside the container and that PYTHONPATH includes the recipe and its dependencies. Keep the image's SDK torch and communications libraries.

Set `DATA` to a directory containing `converted`, `pai` and `cosmos`. Mount the release and any additional processor directories where the conversion script referenced them. Set `SOURCE` to the pinned NVlabs checkout. Use a fresh output directory per run.

```bash
devices=()
for d in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu{0..7}; do devices+=(--device "$d"); done
mkdir -p "$PWD/runs"
docker run --rm "${devices[@]}" --shm-size=96g --ulimit memlock=-1:-1 \
  -v "${DATA:?}:/data:ro" -v "${SOURCE:?}:/source:ro" \
  -v "$DATA/cosmos:/source/nvidia/Cosmos-Reason2-8B:ro" \
  -v "$PWD/best_practice/alpamayo/alpamayo1_x/OpenLoopRL:/recipe:ro" \
  -v "$PWD/runs:/runs" -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 \
  "${RL_IMAGE:?}" bash -ec '
    export PYTHONPATH=/source/recipes:/source/src:${PYTHONPATH:-}
    for name in cosmos-rl redis-server redis-cli; do command -v "$name"; done
    python -c "import torch, vllm, flash_attn; print(torch.__version__, vllm.__version__, flash_attn.__version__)"
    python /recipe/train.py --source /source --model /data/converted --pai /data/pai --run /runs/grpo15 --epochs 1
  '
```

## Motion reward smoke test

The M890 run used `--epochs 1` in place of 15 epochs, SDK 2.2.0, CUDA compatibility 12.9, PyTorch 2.8, vLLM `0.11.0+v0.1.0.ppu2.2.0`, Redis 7.2.5 and the image's FlashAttention 2.7.4.post1. The latter differs from the upstream requirement of 2.8.3 or later. The 1.5 job finished four updates, each with 48 rollouts, and saved sharded training state. HF export was not tested.

| 1.5 update | Mean reward | Trajectory L2 | Iteration seconds |
|---|---:|---:|---:|
| 1 | -0.50232 | 2.37372 | 129.377 |
| 2 | -0.28371 | 1.75936 | 19.079 |
| 3 | -0.34300 | 2.16657 | 18.609 |
| 4 | -0.14344 | 0.85987 | 18.663 |

| R1 update | Mean reward | Trajectory L2 | Iteration seconds |
|---|---:|---:|---:|
| 1 | -0.29860 | 1.53859 | 128.902 |
| 2 | -0.17313 | 1.14399 | 19.088 |
| 3 | -0.37501 | 2.45421 | 18.409 |
| 4 | -0.07299 | 0.54222 | 18.438 |

Both runs exited successfully and saved step-4 checkpoints with four policy shards. These are training batches with different clips. The controller's iteration time excludes portions of rollout generation. The first iteration includes initialization. Use the same seeds, sampling settings, clips and batch order and include end-to-end wall time when comparing hosts.
