# Qwen3.5-VL

Choose the training path before building an image. Each path has its own launcher and settings.

| Task | Runtime | Input | Start here |
|---|---|---|---|
| Fixed-length benchmarks | Native MCore | Synthetic text or images | [Setup](../../docs/qwen3.5/setup.md) · [Results](../../docs/qwen3.5/benchmarks.md#performance-results) |
| Variable-length training | Megatron-Bridge | Packed conversations and images | [Setup and SFT](../../docs/qwen3.5/varlen.md) |

## Run 2B on one node

The fixed-length presets use BF16 and eight M890 cards per node. Preview the 2B launch from the repository root without starting workers.

```bash
cd best_practice/qwen3.5
TUNE_DRY_RUN=1 NUM_IMAGES=0 bash tune_2b.sh
```

Inside the [training container](../../docs/qwen3.5/setup.md#open-the-container), run the same preset from the recipe directory. Set `HF_MODEL` to the local 2B tokenizer folder. The second example adds two images per sample.

```bash
export HF_MODEL=/models/Qwen3.5-2B
NUM_IMAGES=0 bash tune_2b.sh
NUM_IMAGES=2 bash tune_2b.sh
```

Find the training log in `$OUTPUT_DIR/<tag>/train_node0.log` and the exact command in `<tag>/meta/cmd.txt`.

## Fixed-length presets

| Model | Nodes | Benchmark layout | Launcher | Results |
|---|---:|---|---|---|
| Dense 2B / 4B / 9B | 1 | TP1 | [2B](tune_2b.sh) · [4B](tune_4b.sh) · [9B](tune_9b.sh) | [2B](../../docs/qwen3.5/benchmarks.md#2b) · [4B](../../docs/qwen3.5/benchmarks.md#4b) · [9B](../../docs/qwen3.5/benchmarks.md#9b) |
| Dense 27B | 2 | TP1 · FSDP | [27B](tune_27b.sh) | [27B](../../docs/qwen3.5/benchmarks.md#27b) |
| MoE 35B-A3B | 2 | EP16 | [35B-A3B](tune_35b_a3b.sh) | [35B](../../docs/qwen3.5/benchmarks.md#35b-a3b) |
| MoE 122B-A10B | 8 | EP16 · FSDP | [122B-A10B](tune_122b_a10b.sh) | [8K text and two images](../../docs/qwen3.5/122b.md#results) |

For multiple nodes, use the same `MASTER_ADDR` and `MASTER_PORT` on every host. Set `RANK` to the node index, starting at 0.

[Configuration](../../docs/qwen3.5/tuning.md) · [Profiling](../../docs/qwen3.5/profiling.md) · [Long context](../../docs/qwen3.5/long-context.md)

## GoLongRL

See [slime and verl training](../../docs/qwen3.5/golongrl.md) for 32K–256K RL on eight M890 cards.
