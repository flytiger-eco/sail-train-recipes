# SAIL Training Recipes

Train and benchmark models on Zhenwu accelerators with Docker images, launch scripts and measured results.

Use [`master`](https://github.com/flytiger-eco/sail-train-recipes/tree/master) for stable recipes and [`dev`](https://github.com/flytiger-eco/sail-train-recipes/tree/dev) for new recipes and optimizations under validation.

## Choose a recipe

| Model | Workload | Accelerators | Start here |
|---|---|---|---|
| Cosmos3 | Nano and Super video training | 8 M890 | [Setup](best_practice/cosmos3/README.md#build-the-image) · [Results](best_practice/cosmos3/README.md#measured-results) |
| FastWAM | Robotics training on LIBERO and RoboTwin | 8 M890 | [Setup](best_practice/fastwam/README.md#build-an-image-optional) · [Results](best_practice/fastwam/README.md#performance) |
| Qwen3-Omni | 30B-A3B Thinker training | 8 or 16 × 890P, 16 × 810E | [890P](best_practice/qwen3Omni/README.md#890p-quick-start) · [810E](best_practice/qwen3Omni/README.md#810e-quick-start) |
| Qwen3.5-VL | Text and vision training, 2B to 122B | 8, 16 or 64 M890 | [Recipes](best_practice/qwen3.5/README.md) · [4K / 8K](docs/qwen3.5/benchmarks.md#performance-results) · [Long context](docs/qwen3.5/long-context.md) · [SFT](best_practice/qwen3.5/sft/README.md) |
| Qwen3.5-35B-A3B | [GoLongRL](best_practice/qwen3.5/rl/README.md) | 8 M890 | [slime](docs/qwen3.5/golongrl.md#golongrl-long-context-grpo-slime-040-rl) · [verl](docs/qwen3.5/golongrl.md#golongrl-long-context-rl-with-verl-091-8x-m890) |
| Qwen3.8-Next-Flash | Proxy or full 125B-A6B training | 8 or 64 M890 | [Setup](best_practice/qwen4/Qwen3.8-next-flash.md) · [Presets](best_practice/qwen4/Qwen3.8-next-flash.md#presets) |
| Qwen4-35B-A3B | 4K BF16 benchmark (experimental) | 8 or 16 M890 | [Quickstart](best_practice/qwen4/README.md) · [Two nodes](docs/qwen4/35b.md#two-nodes) · [4K results](docs/qwen4/35b.md#4k-results) |
| Wan 2.2 | Text and image to video, 5B | 8 M890 | [Setup](best_practice/wan2.2/README.md#build-the-image) · [Results](best_practice/wan2.2/README.md#measured-results) |

## Contribute

[Report an issue](https://github.com/flytiger-eco/sail-train-recipes/issues) · [Submit a recipe](CONTRIBUTING.md#submitting-pull-requests) · [MIT license](LICENSE)
