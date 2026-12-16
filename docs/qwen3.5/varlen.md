[← Qwen3.5-VL](../../best_practice/qwen3.5/README.md) · [Fixed-length benchmarks](benchmarks.md)

# Variable-length training

The `tune_varlen_*.sh` launchers call [train_qwen35_varlen.py](../../best_practice/qwen3.5/train_qwen35_varlen.py) through Megatron-Bridge. The data loader packs conversations within each microbatch and passes their sequence boundaries to `vlm_step`.

## Prepare the Bridge image

Build [Dockerfile.Qwen35_varlen](../../dockers/Dockerfile.Qwen35_varlen) from the repository root.

```bash
docker build -f dockers/Dockerfile.Qwen35_varlen -t ppu-qwen35-varlen:M890 .
```

Run the image with the repository, dataset, model cache and checkpoint mounted. Use paths visible inside the container.

| Input | What to provide |
|---|---|
| `DATA_DIR` | Directory containing `train.jsonl` and access to the images referenced by the conversations. |
| `SCHEMA_ADAPTER` | `none` for typed LLaVA-NeXT conversations or `cord_v2` for converted CORD-v2 data. |
| `HF_HOME` | Local Hugging Face cache with the model files. The launchers default to offline mode. |
| `PRETRAINED_CHECKPOINT` | For SFT, explicitly select a converted Megatron checkpoint matching the model and sharding layout. |

## Run 2B SFT

**This command starts training.** Variable-length launchers ignore `TUNE_DRY_RUN`.
From the repository root inside the Bridge container, replace the example paths with your mounts.

```bash
cd best_practice/qwen3.5
export DATA_DIR=/data/llava-next/json
export HF_HOME=/models/hf-cache
export PRETRAINED_CHECKPOINT=/checkpoints/Qwen3.5-2B-fsdp-dtensor
bash tune_varlen_2b.sh
```

Other launchers cover [4B](../../best_practice/qwen3.5/tune_varlen_4b.sh), [9B](../../best_practice/qwen3.5/tune_varlen_9b.sh), [27B](../../best_practice/qwen3.5/tune_varlen_27b.sh) and [35B-A3B](../../best_practice/qwen3.5/tune_varlen_35b_a3b.sh).
Check each script's node count and checkpoint defaults. Without a checkpoint, the Python entry point selects pretraining from random initialization.

## Logs and profiling

The [2B launcher](../../best_practice/qwen3.5/tune_varlen_2b.sh) writes logs to `$LOG_DIR/<tag>/train_node<RANK>.log`.
For Asys, set `ENABLE_ASYS=1` and `PROFILE_RANGE=20,20`. The launcher passes the range directly to `prof.sh` through `MODEL_PROFILE_RANGE`.
