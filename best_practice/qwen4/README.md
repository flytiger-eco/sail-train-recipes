# Qwen4-35B-A3B

Run a five-step BF16 benchmark on eight M890 cards with 4,096-token mock sequences.
The [experimental launcher](tune_35b_a3b.sh) uses MegaMoE on one node and DeepEP on two nodes.
[Track support](https://github.com/flytiger-eco/sail-train-recipes/issues/45) · [Qwen3.8-Next-Flash guide](Qwen3.8-next-flash.md)

## Environment

Build from the repository root with Docker BuildKit. Skip the first command if
you already have the [Qwen3.5 base image](../../dockers/Dockerfile.Qwen35).

```bash
docker build -f dockers/Dockerfile.Qwen35 -t ppu-qwen35:M890 .
docker build -f dockers/Dockerfile.Qwen4 -t ppu-qwen4:M890 .
```

## Launch

Preview the command from the repository root with Bash. This starts no workers.

```bash
TUNE_DRY_RUN=1 bash best_practice/qwen4/tune_35b_a3b.sh
```

[Open the container](../../docs/qwen4/35b.md#open-the-container), then run the single-node benchmark.

```bash
bash tune_35b_a3b.sh
```

The default log is `qwen4_runs/megamoe_ep8_s4096_gbs512/train_node0.log`.
The benchmark saves no checkpoints.

[Two nodes](../../docs/qwen4/35b.md#two-nodes) · [4K results](../../docs/qwen4/35b.md#4k-results) · [Real data](../../docs/qwen4/35b.md#real-data) · [Configuration](../../docs/qwen4/35b.md#configuration)
