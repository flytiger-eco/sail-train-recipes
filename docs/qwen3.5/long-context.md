[← Qwen3.5 benchmarks](../../best_practice/qwen3.5/benchmark/README.md) · [4K and 8K results](benchmarks.md) · [Setup](setup.md)

# Long-context benchmarks

See [tuned text results](tuned-text.md) for 16K and 32K experiments with fused cross entropy, CP communication and EP8.

Median TFLOP/s per card over steps 12–20 of a 20-step run. All rows use BF16 synthetic text on M890P (144 GiB), with profiling and checkpoint writes disabled.

| Model | Cards | TP | 16K · CP2 | 32K · CP4 | 64K · CP8 |
|---|---:|---:|---:|---:|---:|
| [2B](../../best_practice/qwen3.5/benchmark/tune_2b.sh) | 8 | 1 | 186.7 | 178.0 | 169.6 |
| [4B](../../best_practice/qwen3.5/benchmark/tune_4b.sh) | 8 | 1 | 203.0 | 191.6 | 179.7 |
| [9B](../../best_practice/qwen3.5/benchmark/tune_9b.sh) | 8 | 1 | 241.8 | 228.6 | 213.2 |
| [27B](../../best_practice/qwen3.5/benchmark/tune_27b.sh) | 16 | 2 | 221.1 | 207.5 | 193.6 |
| [35B-A3B](../../best_practice/qwen3.5/benchmark/tune_35b_a3b.sh) | 16 | 1 | 127.2 | 128.4 | 131.3 |

[Results CSV](long-context.csv) · [CI presets](../../.github/workflows/qwen35-train-ci.yml) · [Historical Bridge results](https://github.com/flytiger-eco/sail-train-recipes/blob/4849a42b533b1de14103fd5f93444253403ff683/docs/qwen3.5/long-context.md#historical-results)

## Run a benchmark

Run from `best_practice/qwen3.5/benchmark` in the [training container](setup.md#open-the-container). Set `model` and `HF_MODEL` to the matching launcher name and local tokenizer folder. For two nodes, use the same `MASTER_ADDR` and `MASTER_PORT` and set `RANK` to 0 or 1.

```bash
# Choose 2b, 4b, 9b, 27b or 35b_a3b. Each node uses eight cards.
model=9b
export HF_MODEL=/models/Qwen3.5-9B
export NUM_IMAGES=0 ENABLE_CUDA_GRAPH=0
export OUTPUT_DIR="./runs/node-${RANK:-0}"

# Pick one length. Run the same command on each node.
SEQ_LEN=16384 CP=2 bash "tune_${model}.sh"
SEQ_LEN=32768 CP=4 bash "tune_${model}.sh"
SEQ_LEN=65536 CP=8 bash "tune_${model}.sh"
```

## Measurement details

December 2026 · [Recipes 4849a42b](https://github.com/flytiger-eco/sail-train-recipes/tree/4849a42b533b1de14103fd5f93444253403ff683/best_practice/qwen3.5) · [MCore 2ef1b84e](https://github.com/flytiger-eco/Megatron-LM-for-sail/commit/2ef1b84ecefe0ab16ff0b7c4d7da9a03c8781aea) · SDK 2.2.0 · PyTorch 2.10

All runs use chunkwise GDN context parallelism, PP1, microbatch 1 and eight gradient accumulation steps. 27B uses Megatron-FSDP. 35B-A3B uses EP16, DeepEP and forced routing balance with expert communication overlap disabled.
