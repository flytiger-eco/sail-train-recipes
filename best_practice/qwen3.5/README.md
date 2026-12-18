# Qwen3.5-VL

Choose a task before building an image. Each directory has its own launchers.

| Task | Framework | Input | Guides |
|---|---|---|---|
| [Benchmark](benchmark/README.md) | Native MCore | Fixed-length mock text or images | [4K and 8K results](../../docs/qwen3.5/benchmarks.md) · [Long context (2B to 35B)](../../docs/qwen3.5/long-context.md) · [Profiling](../../docs/qwen3.5/profiling.md) |
| [SFT](sft/README.md) | Megatron-Bridge | Packed conversations and images | [Prepare the image](../../docs/qwen3.5/varlen.md#prepare-the-bridge-image) · [Run 2B SFT](../../docs/qwen3.5/varlen.md#run-2b-sft) |
| [RL](rl/README.md) | slime or verl | GoLongRL on 35B-A3B | [slime](../../docs/qwen3.5/golongrl.md#golongrl-long-context-grpo-slime-040-rl) · [verl](../../docs/qwen3.5/golongrl.md#golongrl-long-context-rl-with-verl-091-8x-m890) |

For BF16 mock text on M890P, the [tuned 8K–32K presets](../../docs/qwen3.5/tuned-text.md)
reached 234.63 TFLOP/s per card for 2B at 8K and 135.42 for 35B-A3B at 16K.
Existing model launchers keep their defaults.

## Updating existing commands

Update the working directory in your launch scripts. Benchmark and SFT launchers share filenames but use different images.

| Previous path under `best_practice/qwen3.5/` | New path under the same directory |
|---|---|
| `tune_2b.sh` | `benchmark/tune_2b.sh` |
| `tune_varlen_2b.sh` | `sft/tune_2b.sh` |
| `tune_slime_golongrl.sh` | `rl/slime/train.sh` |
| `tune_verl_golongrl.sh` | `rl/verl/train.sh` |
