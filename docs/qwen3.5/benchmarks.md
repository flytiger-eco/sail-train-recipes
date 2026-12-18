[← Qwen3.5-VL recipes](../../best_practice/qwen3.5/README.md) · [All guides](../README.md)

# Qwen3.5 benchmarks

See [tuned text results](tuned-text.md) for alternative microbatches and EP8 at 8K–32K.

## Performance results

Median TFLOP/s per card over steps 12–20 of a 20-step run. All rows use TP1, PP1, CP1 and MBS1.
Input resolution is set to 1920 × 1080. A dash marks a configuration without a reported result.

| Model and launcher | Cards | 4K text | 4K · 2 images | 8K text | 8K · 2 images | 8K · 4 images |
|---|---:|---:|---:|---:|---:|---:|
| [2B](../../best_practice/qwen3.5/benchmark/tune_2b.sh) | 8 | 200.9 | 150.2 | 221.8 | — | 158.4 |
| [4B](../../best_practice/qwen3.5/benchmark/tune_4b.sh) | 8 | 210.5 | 168.1 | 227.2 | — | 178.6 |
| [9B](../../best_practice/qwen3.5/benchmark/tune_9b.sh) | 8 | 252.3 | 185.9 | 265.1 | — | 193.0 |
| [27B](../../best_practice/qwen3.5/benchmark/tune_27b.sh) | 16 | 246.9 | 218.1 | 241.9 | — | 204.9 |
| [35B-A3B](../../best_practice/qwen3.5/benchmark/tune_35b_a3b.sh) | 16 | 122.6 | 119.3 | 139.6 | — | 127.5 |
| [122B-A10B](../../best_practice/qwen3.5/benchmark/tune_122b_a10b.sh) | 64 | — | — | 161.3 | 148.8 | — |

See [measurement details](#measurement-details) for batch sizes and memory settings.
These short runs measure throughput only.

## Run a benchmark

From the [training container](setup.md#open-the-container), choose one command below and set `HF_MODEL` to its matching folder.
Each node uses eight cards. For multi-node runs, set the same `MASTER_ADDR`
(rank 0's reachable IP) and `MASTER_PORT` on every node. Set `RANK` to the
zero-based node index. Launch the same command on each node.

```bash
# Example environment for the first node of a two-node run
export MASTER_ADDR=192.0.2.10  # replace with the rank-0 address
export MASTER_PORT=29501
export RANK=0
export OUTPUT_DIR="./runs/node-$RANK"  # keep per-node metadata separate on shared storage
```

To inspect a command without starting training, prefix it with `TUNE_DRY_RUN=1`.
Each script writes the command, environment and per-node logs under `OUTPUT_DIR`.

### 2B

1 node · 4K text **200.9** · 8K text **221.8** TFLOP/s per card · [All results](#performance-results)

```bash
export HF_MODEL=/models/Qwen3.5-2B
SEQ_LEN=4096 NUM_IMAGES=0 bash tune_2b.sh
SEQ_LEN=4096 NUM_IMAGES=2 bash tune_2b.sh
SEQ_LEN=8192 NUM_IMAGES=0 bash tune_2b.sh
SEQ_LEN=8192 NUM_IMAGES=4 bash tune_2b.sh
```

### 4B

1 node · 4K text **210.5** · 8K text **227.2** TFLOP/s per card · [All results](#performance-results)

```bash
export HF_MODEL=/models/Qwen3.5-4B
SEQ_LEN=4096 NUM_IMAGES=0 bash tune_4b.sh
SEQ_LEN=4096 NUM_IMAGES=2 bash tune_4b.sh
SEQ_LEN=8192 NUM_IMAGES=0 bash tune_4b.sh
SEQ_LEN=8192 NUM_IMAGES=4 bash tune_4b.sh
```

### 9B

1 node · 4K text **252.3** · 8K text **265.1** TFLOP/s per card · [All results](#performance-results)

```bash
export HF_MODEL=/models/Qwen3.5-9B
SEQ_LEN=4096 NUM_IMAGES=0 bash tune_9b.sh
SEQ_LEN=4096 NUM_IMAGES=2 bash tune_9b.sh
SEQ_LEN=8192 NUM_IMAGES=0 bash tune_9b.sh
SEQ_LEN=8192 NUM_IMAGES=4 bash tune_9b.sh
```

### 27B

2 nodes · 4K text **246.9** · 8K text **241.9** TFLOP/s per card · [All results](#performance-results)

```bash
export HF_MODEL=/models/Qwen3.5-27B
SEQ_LEN=4096 NUM_IMAGES=0 bash tune_27b.sh
SEQ_LEN=4096 NUM_IMAGES=2 bash tune_27b.sh
SEQ_LEN=8192 NUM_IMAGES=0 bash tune_27b.sh
SEQ_LEN=8192 NUM_IMAGES=4 bash tune_27b.sh
```

### 35B-A3B

2 nodes · 4K text **122.6** · 8K text **139.6** TFLOP/s per card · [All results](#performance-results)

```bash
export HF_MODEL=/models/Qwen3.5-35B-A3B
SEQ_LEN=4096 NUM_IMAGES=0 ENABLE_EP_OVERLAP=1 bash tune_35b_a3b.sh
SEQ_LEN=4096 NUM_IMAGES=2 bash tune_35b_a3b.sh
SEQ_LEN=8192 NUM_IMAGES=0 ENABLE_EP_OVERLAP=1 bash tune_35b_a3b.sh
SEQ_LEN=8192 NUM_IMAGES=4 bash tune_35b_a3b.sh
```

### 122B-A10B

8 nodes · 8K text **161.3** · 8K with two images **148.8** TFLOP/s per card · [All results](#performance-results)

Use the [122B benchmark commands](122b.md#run-the-8k-benchmarks) for the shared settings and per-input overrides.

## Measurement details

The December 2026 runs used 144 GiB cards on ICN64, BF16 and mock data.
All runs used SDK 2.2.0, PyTorch 2.10 and [MCore 2ef1b84e](https://github.com/flytiger-eco/Megatron-LM-for-sail/commit/2ef1b84ecefe0ab16ff0b7c4d7da9a03c8781aea).
The 2B–35B runs used [Recipes f3b1761d](https://github.com/flytiger-eco/sail-train-recipes/tree/f3b1761d24a2a27f6713bcf27785aa63af984b84/best_practice/qwen3.5) on M890.
The 122B runs used [Recipes 4849a42b](https://github.com/flytiger-eco/sail-train-recipes/tree/4849a42b533b1de14103fd5f93444253403ff683/best_practice/qwen3.5) on M890P with Transformer Engine 2.18.0+3b55506.
The [CSV](performance.csv) reports medians for steps 12–20 with profiling and checkpoint writes off.

- **2B, 4B, 9B** use DP8, GA8 and global batch 64. The 9B four-image run offloads 20 vision layers.
- **27B** uses Megatron-FSDP, DP16, GA8 and global batch 128. At 8K it recomputes 32 layers for text or 56 layers for four images. Four images also require 20 layers of vision offload in this preset.
- **35B-A3B** uses EP16, DP16, GA8 and global batch 128. Image runs offload 20 vision layers.
- **122B-A10B** uses Megatron-FSDP, EP16, DP64, GA2, global batch 128 and one MTP layer. Both 8K runs use DeepEP autotuning, three activation offload modules and selective recomputation.

Both MoE models use forced routing balance. All 22 runs completed 20 steps with no skipped steps or NaNs.
In the CSV, `recompute_layers` counts fully recomputed layers and `ep_overlap` tracks expert parallel communication overlap. Selective recomputation and shared expert overlap are listed in the [122B guide](122b.md#run-the-8k-benchmarks).
The 2B–35B scripts reserve up to 8,192 image tokens per sample.
