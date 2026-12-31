[← Qwen3.5-VL recipes](../../../../docs/qwen3.5/README.md) · [Benchmark](../README.md)

# Fixed-length setup on M890

These benchmarks use native MCore and [pretrain_qwen35.py](../pretrain_qwen35.py).
For packed conversations, follow the [Megatron-Bridge guide](../../../../best_practice/sft/qwen3.5/README.md).

## Build and run

Build the [M890 image](../Dockerfile) from `benchmark/mcore/qwen3.5`.
Local and CD builds compile Transformer Engine with four parallel jobs by default.

```bash
docker build -f Dockerfile -t ppu-qwen35:M890 .
```

To override the default, pass a positive integer as a build argument.
For example, on a host with enough memory for eight jobs, use
`docker build --build-arg MAX_JOBS=8 -t ppu-qwen35:M890 .`.

Use the same image and source revision on each node. Set `MODEL_ROOT` to a directory
containing the Hugging Face model folders, such as `Qwen3.5-2B`.
This example uses a privileged container on a dedicated training host.

```bash
docker run -it --privileged --network host --ipc host --init \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /etc/environment:/etc/environment:ro \
  -v "$PWD:/workspace/recipe" \
  -v "${MODEL_ROOT:?Set MODEL_ROOT to the host model directory}:/models:ro" \
  -w /workspace/recipe \
  ppu-qwen35:M890 bash
```

## Open the container

The run command opens a shell in `/workspace/recipe`. In each container, build the dataset helper once.

```bash
make -C /workspace/Megatron-LM-for-sail/megatron/core/datasets
```

Use the [benchmark commands](benchmarks.md#run-a-benchmark) to set the model path and node rank.

## Check the installation

With `HF_MODEL` pointing to the 2B tokenizer, run `bash internal/smoke.sh` for a two-step proxy test.

## Migrating fixed-length runs

Rebuild the image if you used the old Bridge launchers. For `CKPT_LOAD` and `CKPT_RESUME`, use a compatible HybridModel checkpoint. Bridge GPT checkpoints cannot load directly.

## NVIDIA upstream

For the [upstream entry point](../internal/upstream_optimizations.sh), comment out the `apply_sail_optimizations` call in [common.sh](../internal/common.sh). Set `MEGATRON_LM_PATH` to a compatible NVIDIA checkout and use its CUDA, PyTorch and TE environment. Its single square mock image differs from the published workloads.
