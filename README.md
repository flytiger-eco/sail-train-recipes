# SAIL Training Recipes

Train and benchmark models on Zhenwu accelerators with Docker images, launch scripts and measured results.

Use [`master`](https://github.com/flytiger-eco/sail-train-recipes/tree/master) for stable recipes and [`dev`](https://github.com/flytiger-eco/sail-train-recipes/tree/dev) for new recipes and optimizations under validation.

## Choose a recipe

Browse [benchmarks](benchmark/) by framework or [best practices](best_practice/) by task. Each case contains its own build instructions, Dockerfile and patches. The [model guides](docs/README.md) link to all cases for each model.

| Model | Workload | Accelerators | Start here |
|---|---|---|---|
| [Cosmos3](docs/cosmos3/README.md) | Nano and Super video training | 8 M890 | [Setup](benchmark/cosmos_framework/cosmos3/README.md#build-the-image) · [Results](benchmark/cosmos_framework/cosmos3/README.md#measured-results) |
| [FastWAM](docs/fastwam/README.md) | Robotics training on LIBERO and RoboTwin | 8 M890 | [Setup](best_practice/embodied/fastwam/README.md#build-an-image-optional) · [Results](best_practice/embodied/fastwam/README.md#performance) |
| [Qwen3-Omni](docs/qwen3_omni/README.md) | 30B-A3B Thinker training | 8 or 16 × 890P, 16 × 810E | [890P](best_practice/sft/qwen3_omni/README.md#890p-quick-start) · [810E](best_practice/sft/qwen3_omni/README.md#810e-quick-start) |
| Qwen3.5-VL | Text and vision training, 2B to 122B | 8, 16 or 64 M890 | [Recipes](docs/qwen3.5/README.md) · [4K / 8K](benchmark/mcore/qwen3.5/docs/benchmarks.md#performance-results) · [Long context](benchmark/mcore/qwen3.5/docs/long-context.md) · [SFT](best_practice/sft/qwen3.5/README.md) |
| Qwen3.5-35B-A3B | [GoLongRL](docs/qwen3.5/README.md) | 8 M890 | [slime](best_practice/rl/qwen3.5_golongrl_slime/README.md) · [verl](best_practice/rl/qwen3.5_golongrl_verl/README.md) |
| [Wan 2.2](docs/wan2.2/README.md) | Text and image to video, 5B | 8 M890 | [Setup](benchmark/videox_fun/wan2.2/README.md#build-the-image) · [Results](benchmark/videox_fun/wan2.2/README.md#measured-results) |

## Choose package mirrors

Local and CD builds default to PyPI (`https://pypi.org/simple/`) and the
Ubuntu archive (`https://archive.ubuntu.com/ubuntu/`). To use mirrors in
China, pass build arguments from the repository root, for example

```bash
docker build -t wan2.2:local \
  --build-arg APT_MIRROR=https://mirrors.aliyun.com/ubuntu/ \
  --build-arg PYPI_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
  benchmark/videox_fun/wan2.2
```

- `PYPI_INDEX_URL` sets the pip index for all cases and the uv index for Qwen3-Omni.
- `APT_MIRROR` sets the Ubuntu archive for Cosmos3, FastWAM and Wan 2.2.
  Omit it for cases that do not install system packages.
- Specialized wheels use separate indexes. Qwen3.5 MCore and SFT Bridge use
  `PPU_INDEX_URL` for FlyTiger wheels. FastWAM uses `PYTORCH_CPU_INDEX_URL`
  for the CPU build of TorchCodec. Keep these defaults unless your mirror
  carries the exact wheels.

Use public URLs without credentials. Build arguments can appear in image
metadata and logs.

## Contribute

[Report an issue](https://github.com/flytiger-eco/sail-train-recipes/issues) · [Submit a recipe](CONTRIBUTING.md#submitting-pull-requests) · [Agent skills](skills/README.md) · [MIT license](LICENSE)
