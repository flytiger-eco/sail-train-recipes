# Qwen3.5 fixed-length benchmarks

[All Qwen3.5 recipes](../../../docs/qwen3.5/README.md) · [Build the image](docs/setup.md) · [4K and 8K results](docs/benchmarks.md)

## Run 2B on one node

The fixed-length presets use BF16 and eight M890 cards per node. Preview the 2B launch from the repository root without starting workers.

```bash
cd benchmark/mcore/qwen3.5
TUNE_DRY_RUN=1 NUM_IMAGES=0 bash tune_2b.sh
```

Inside the [training container](docs/setup.md#open-the-container), run the same preset from the recipe directory. Set `HF_MODEL` to the local 2B tokenizer folder. The second example adds two images per sample.

```bash
export HF_MODEL=/models/Qwen3.5-2B
NUM_IMAGES=0 bash tune_2b.sh
NUM_IMAGES=2 bash tune_2b.sh
```

Find the training log in `$OUTPUT_DIR/<tag>/train_node0.log` and the exact command in `<tag>/meta/cmd.txt`.

## Fixed-length presets

| Model | Nodes | Benchmark layout | Launcher | Results |
|---|---:|---|---|---|
| Dense 2B / 4B / 9B | 1 | TP1 | [2B](tune_2b.sh) · [4B](tune_4b.sh) · [9B](tune_9b.sh) | [2B](docs/benchmarks.md#2b) · [4B](docs/benchmarks.md#4b) · [9B](docs/benchmarks.md#9b) |
| Dense 27B | 2 | TP1 · FSDP | [27B](tune_27b.sh) | [27B](docs/benchmarks.md#27b) |
| MoE 35B-A3B | 2 | EP16 | [35B-A3B](tune_35b_a3b.sh) | [35B](docs/benchmarks.md#35b-a3b) |
| MoE 122B-A10B | 8 | EP16 · FSDP | [122B-A10B](tune_122b_a10b.sh) | [8K text and two images](docs/122b.md#results) |

For multiple nodes, use the same `MASTER_ADDR` and `MASTER_PORT` on every host. Set `RANK` to the node index, starting at 0.

[Configuration](docs/tuning.md) · [Profiling](docs/profiling.md) · [Long context](docs/long-context.md)
