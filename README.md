# SAIL Training Recipes

Train and benchmark models on Zhenwu accelerators with Docker images, launch scripts and measured results.

Use [`master`](https://github.com/flytiger-eco/sail-train-recipes/tree/master) for stable recipes and [`dev`](https://github.com/flytiger-eco/sail-train-recipes/tree/dev) for new recipes and optimizations under validation.

## Choose a recipe

| Model | Workload | Accelerators | Start here |
|---|---|---|---|
| Alpamayo R1 | VLM and trajectory expert SFT in two stages | 4 M890 smoke test | [Setup](best_practice/alpamayo/alpamayo1/Alpamayo1SFT/README.md) |
| Alpamayo 1 and 1.5 | Open-loop GRPO with Cosmos-RL | 5 M890 on an 8-card host | [Configuration and results](best_practice/alpamayo/alpamayo1_x/OpenLoopRL/README.md) |
| Alpamayo 1.5 | Closed-loop Flow-GRPO with AlpaGym, AlpaSim and NuRec | 6 M890 on an 8-card host | [Build and train](best_practice/alpamayo/alpamayo1.5/Alpamayo.AlpaGym/README.md) |
| Alpamayo 1.5 | Navigation SFT, two stages, and LingoQA configuration | 4 M890 navigation smoke test | [Setup](best_practice/alpamayo/alpamayo1.5/Alpamayo1.5SFT/README.md) |
| Alpamayo 2 Edge | Joint driving SFT | 4 M890 smoke test | [Setup](best_practice/alpamayo/alpamayo2/Alpamayo2Edge/README.md) |
| Alpamayo 2 Super | Stage-1 VLM SFT with ZeRO-3 | 8 or 16 M890 | [Setup and results](best_practice/alpamayo/alpamayo2/Alpamayo2Super/README.md) |
| Cosmos3 | Nano and Super video training | 8 M890 | [Setup](best_practice/cosmos3/README.md#build-the-image) · [Results](best_practice/cosmos3/README.md#measured-results) |
| FastWAM | Robotics training on LIBERO and RoboTwin | 8 M890 | [Setup](best_practice/fastwam/README.md#build-an-image-optional) · [Results](best_practice/fastwam/README.md#performance) |
| Qwen3-Omni | 30B-A3B Thinker training | 8 or 16 × 890P, 16 × 810E | [890P](best_practice/qwen3Omni/README.md#890p-quick-start) · [810E](best_practice/qwen3Omni/README.md#810e-quick-start) |
| Qwen3.5-VL | Text and vision training, 2B to 122B | 8, 16 or 64 M890 | [Recipes](best_practice/qwen3.5/README.md) · [4K / 8K](docs/qwen3.5/benchmarks.md#performance-results) · [Long context](docs/qwen3.5/long-context.md) · [SFT](best_practice/qwen3.5/sft/README.md) |
| Qwen3.5-35B-A3B | [GoLongRL](best_practice/qwen3.5/rl/README.md) | 8 M890 | [slime](docs/qwen3.5/golongrl.md#golongrl-long-context-grpo-slime-040-rl) · [verl](docs/qwen3.5/golongrl.md#golongrl-long-context-rl-with-verl-091-8x-m890) |
| Wan 2.2 | Text and image to video, 5B | 8 M890 | [Setup](best_practice/wan2.2/README.md#build-the-image) · [Results](best_practice/wan2.2/README.md#measured-results) |

## Contribute

[Report an issue](https://github.com/flytiger-eco/sail-train-recipes/issues) · [Submit a recipe](CONTRIBUTING.md#submitting-pull-requests) · [MIT license](LICENSE)
