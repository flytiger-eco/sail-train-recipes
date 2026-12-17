# Qwen3.5 variable-length SFT

[All Qwen3.5 recipes](../README.md) · [Bridge image and dataset](../../../docs/qwen3.5/varlen.md) · [Logs and profiling](../../../docs/qwen3.5/varlen.md#logs-and-profiling)

The [training entry point](train_qwen35_varlen.py) packs conversations and images using Dynamic CP by default.
Use the [2B example](../../../docs/qwen3.5/varlen.md#run-2b-sft) to set the dataset, model cache and checkpoint paths inside the Bridge container.

| Model | Launcher |
|---|---|
| 2B | [tune_2b.sh](tune_2b.sh) |
| 4B | [tune_4b.sh](tune_4b.sh) |
| 9B | [tune_9b.sh](tune_9b.sh) |
| 27B | [tune_27b.sh](tune_27b.sh) |
| 35B-A3B | [tune_35b_a3b.sh](tune_35b_a3b.sh) |

Use `PRINT_COMMAND_ONLY=1 bash tune_2b.sh` to preview an SFT command.
The [benchmark](../benchmark/README.md) option `TUNE_DRY_RUN=1` is rejected by SFT launchers.

- [Dynamic CP and FSDP defaults](../../../docs/qwen3.5/varlen.md#variable-length-sft-on-llava-next)
- [Generate mixed-length training data](../../../docs/qwen3.5/varlen.md#reproduce-mixed-dynamic-cp-with-synthetic-images-and-text)
- [Experimental 27B ZeRO-3 profile](../../../docs/qwen3.5/varlen.md#experimental-27b-dynamic-cp-with-zero-3)
