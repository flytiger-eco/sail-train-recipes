# Qwen3.5 variable-length SFT

[All Qwen3.5 recipes](../README.md) · [Bridge image and dataset](../../../docs/qwen3.5/varlen.md) · [Logs and profiling](../../../docs/qwen3.5/varlen.md#logs-and-profiling)

The [training entry point](train_qwen35_varlen.py) packs conversations and images within each microbatch.
Use the [2B example](../../../docs/qwen3.5/varlen.md#run-2b-sft) to set the dataset, model cache and checkpoint paths inside the Bridge container.

| Model | Launcher |
|---|---|
| 2B | [tune_2b.sh](tune_2b.sh) |
| 4B | [tune_4b.sh](tune_4b.sh) |
| 9B | [tune_9b.sh](tune_9b.sh) |
| 27B | [tune_27b.sh](tune_27b.sh) |
| 35B-A3B | [tune_35b_a3b.sh](tune_35b_a3b.sh) |

These scripts start training. Use [benchmark](../benchmark/README.md) to preview a fixed-length command with `TUNE_DRY_RUN=1`.
