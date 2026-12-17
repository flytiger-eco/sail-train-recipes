[← Qwen3.5-VL](../../best_practice/qwen3.5/README.md) · [122B FSDP](122b.md) · [Measurement setup](benchmarks.md#measurement-details)

# Long context

Run from `best_practice/qwen3.5/benchmark`. The scripts select chunkwise context parallelism (CP) by default.

```bash
# 9B · one node · 32K
NUM_IMAGES=0 SEQ_LEN=32768 CP=4 ENABLE_CUDA_GRAPH=0 bash tune_9b.sh

# 35B · two nodes · 64K. Set MASTER_ADDR and RANK (0 or 1) on each node.
NUM_IMAGES=0 SEQ_LEN=65536 CP=8 ENABLE_CUDA_GRAPH=0 bash tune_35b_a3b.sh
```

See the [CI matrix](../../.github/workflows/qwen35-train-ci.yml) for the 16K, 32K and 64K launch settings.

## Historical results

**Sequence length / TFLOP/s per GPU** · M890 · Megatron-Bridge · 2026-11-03

Text only, microbatch 1, 8 accumulation steps. These measurements predate the current `dev` launchers.

| Model | Nodes | CP 1 | CP 2 | CP 4 | CP 8 |
|---|---:|---:|---:|---:|---:|
| [2B](../../best_practice/qwen3.5/benchmark/tune_2b.sh) | 1 | 16K / 219.6 | 32K / 189.4 | 64K / 169.1 | 128K / 163.0 |
| [4B](../../best_practice/qwen3.5/benchmark/tune_4b.sh) | 1 | 8K / 219.3 | 16K / 194.9 | 32K / 178.2 | 64K / 169.6 |
| [9B](../../best_practice/qwen3.5/benchmark/tune_9b.sh) | 1 | 8K / 262.1 | 16K / 238.5 | 32K / 218.6 | 64K / 205.2 |
| [27B](../../best_practice/qwen3.5/benchmark/tune_27b.sh) · TP2 | 2 | 8K / 224.7 | 16K / 210.6 | 32K / 203.7 | 64K / 192.2 |
| [35B-A3B](../../best_practice/qwen3.5/benchmark/tune_35b_a3b.sh) · EP16 | 2 | 8K / 133.2 | 16K / 119.6 | 32K / 116.2 | 64K / 118.6 |
