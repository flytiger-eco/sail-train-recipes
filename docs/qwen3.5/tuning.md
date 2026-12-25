[← Qwen3.5-VL](../../best_practice/qwen3.5/README.md) · [Benchmarks](benchmarks.md) · [Profiling](profiling.md)

# Fixed-length configuration

Start with a [benchmark preset](benchmarks.md#run-a-benchmark). The native MCore launchers read environment variables before building the training command. For packed conversation data, use [variable-length training](../../best_practice/qwen3.5/sft/README.md).

## Common options

From `best_practice/qwen3.5/benchmark`, preview an 8K text run on one node.

```bash
TUNE_DRY_RUN=1 SEQ_LEN=8192 NUM_IMAGES=0 bash tune_2b.sh
```

| To change | Set |
|---|---|
| Tokenizer and processor | `HF_MODEL` points to the local model folder. |
| Sample shape | `SEQ_LEN` sets the token budget. Use `NUM_IMAGES=0` for text only. |
| Vision input | `IMAGE_SIZE_W`, `IMAGE_SIZE_H` and `IMAGE_SEQ_LENGTH` control resolution and visual token budget. |
| Run length | `TRAIN_ITERS` sets the number of optimizer steps. |

## Parallelism and batch size

`TP`, `PP`, `CP` and `EP` control tensor, pipeline, context and expert parallelism.
For the published presets, DP = cards / (TP × PP × CP). Global batch = `MBS` × `GA` × DP.

The 27B preset uses 16 cards, TP1, PP1, CP1, MBS1 and GA8 for a global batch of 128.
Setting `TP=2` halves DP and the global batch to 8 and 64 respectively.

## Memory

| Setting | When to use it |
|---|---|
| `USE_FSDP=1` | Shard model state across data-parallel ranks. Requires PP1. |
| `RECOMPUTE_MODE` | Choose `none`, `selective`, `full` or `block`. For `block`, set `RECOMPUTE_NUM_LAYERS`. |
| `VISION_OFFLOAD_NUM_LAYERS` | Offload vision activations for the specified number of layers. Set to 0 to disable. |

## SAIL optimization switches

| Setting | Effect |
|---|---|
| `ENABLE_DEEPEP_AUTOTUNE=1` | Tune DeepEP dispatch and combine on supported MoE presets. |
| `ENABLE_EP_OVERLAP=1` | Overlap expert communication for 35B-A3B text with TP1, CP1, PP1, EP > 1, MTP and recomputation off. |
| `CUDA_GRAPH_MODULES` | Select TE graph modules. Use `ENABLE_CUDA_GRAPH=0` to disable graphs. |
| `QWEN35_IMPLEMENTATION=native` | Use native vision encoder interpolation within the SAIL recipe. |
| `MEGATRON_SWIGLU_USE_CUDAC=0` | Disable CUDAC SwiGLU. |
| `CROSS_ENTROPY_FUSION_IMPL=none` | Disable fused cross entropy. |

See the [launcher](../../best_practice/qwen3.5/benchmark/internal/common.sh), [model](../../best_practice/qwen3.5/benchmark/internal/qwen_model_template.sh), [parallel layout](../../best_practice/qwen3.5/benchmark/internal/parallel_template.sh) and [SAIL defaults](../../best_practice/qwen3.5/benchmark/internal/sail_optimizations.sh) for implementation details.
