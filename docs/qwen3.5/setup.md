[← Qwen3.5-VL recipes](../../best_practice/qwen3.5/README.md) · [All guides](../README.md)

# Fixed-length setup on M890

These benchmarks use native MCore and [pretrain_qwen35.py](../../best_practice/qwen3.5/benchmark/pretrain_qwen35.py).
For packed conversations, follow the [Megatron-Bridge guide](../../best_practice/qwen3.5/sft/README.md).

## Build and run

Build the [M890 image](../../dockers/Dockerfile.Qwen35) from the repository root.
Use the same image and source revision on each node. Set `MODEL_ROOT` to a directory
containing the Hugging Face model folders, such as `Qwen3.5-2B`.
This example uses a privileged container on a dedicated training host.

```bash
docker build -f dockers/Dockerfile.Qwen35 -t ppu-qwen35:M890 .
docker run -it --privileged --network host --ipc host --init \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /etc/environment:/etc/environment:ro \
  -v "$PWD:/workspace/sail-train-recipes" \
  -v "${MODEL_ROOT:?Set MODEL_ROOT to the host model directory}:/models:ro" \
  -w /workspace/sail-train-recipes/best_practice/qwen3.5/benchmark \
  ppu-qwen35:M890 bash
```

## Open the container

The run command opens a shell in `best_practice/qwen3.5/benchmark`. In each container, build the dataset helper once.

```bash
make -C /workspace/Megatron-LM-for-sail/megatron/core/datasets
```

Use the [benchmark commands](benchmarks.md#run-a-benchmark) to set the model path and node rank.

## Check the installation

With `HF_MODEL` pointing to the 2B tokenizer, run `bash internal/smoke.sh` for a two-step proxy test.

## Migrating fixed-length runs

Rebuild the image if you used the old Bridge launchers. For `CKPT_LOAD` and `CKPT_RESUME`, use a compatible HybridModel checkpoint. Bridge GPT checkpoints cannot load directly.

## NVIDIA upstream

For the [upstream entry point](../../best_practice/qwen3.5/benchmark/internal/upstream_optimizations.sh), comment out the `apply_sail_optimizations` call in [common.sh](../../best_practice/qwen3.5/benchmark/internal/common.sh). Set `MEGATRON_LM_PATH` to a compatible NVIDIA checkout and use its CUDA, PyTorch and TE environment. Its single square mock image differs from the published workloads.
