# Qwen3.5-VL

[All models](../../README.md)

Choose the case before building an image. The benchmark and SFT launchers share filenames but use different images and input formats.

| Case | Model | Hardware | Reproduction guide |
|---|---|---|---|
| [MCore benchmark](../../benchmark/mcore/qwen3.5/README.md) | 2B, 4B, 9B, 27B, 35B-A3B | 8 or 16 M890 | [4K / 8K](../../benchmark/mcore/qwen3.5/docs/benchmarks.md) · [Long context](../../benchmark/mcore/qwen3.5/docs/long-context.md) · [Profiling](../../benchmark/mcore/qwen3.5/docs/profiling.md) |
| [MCore benchmark](../../benchmark/mcore/qwen3.5/README.md) | 122B-A10B | 64 M890P | [8K with FSDP](../../benchmark/mcore/qwen3.5/docs/122b.md) |
| [Bridge SFT](../../best_practice/sft/qwen3.5/README.md) | 2B, 4B, 9B, 27B, 35B-A3B | 8 or 16 M890 | [One node](../../best_practice/sft/qwen3.5/README.md#run-2b-sft) · [Two nodes](../../best_practice/sft/qwen3.5/README.md#run-on-two-nodes) |
| [GoLongRL with slime](../../best_practice/rl/qwen3.5_golongrl_slime/README.md) | 35B-A3B | 8 M890 | [Prepare JSONL and convert weights](../../best_practice/rl/qwen3.5_golongrl_slime/README.md#quick-start) |
| [GoLongRL with verl](../../best_practice/rl/qwen3.5_golongrl_verl/README.md) | 35B-A3B | 8 M890P (setup) | [Prepare Parquet and load HF weights](../../best_practice/rl/qwen3.5_golongrl_verl/README.md#quick-start) |

The verl guide lists M890P for setup and M890 for the [published timings](../../best_practice/rl/qwen3.5_golongrl_verl/README.md#performance-results).

## Updating existing commands

Build the image from the new directory. For GoLongRL, replace `train.sh` with `run.sh`.

| Previous directory under `best_practice/qwen3.5/` | New directory from the repository root | Example |
|---|---|---|
| `benchmark/` | `benchmark/mcore/qwen3.5/` | `TUNE_DRY_RUN=1 bash tune_2b.sh` |
| `sft/` | `best_practice/sft/qwen3.5/` | `bash tune_2b.sh` |
| `rl/slime/` | `best_practice/rl/qwen3.5_golongrl_slime/` | `bash run.sh` |
| `rl/verl/` | `best_practice/rl/qwen3.5_golongrl_verl/` | `bash run.sh` |
