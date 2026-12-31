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

## Skills

| Skill | What it helps you do |
|---|---|
| [ppu-model-onboarding](skills/ppu-model-onboarding/SKILL.md) | Find a compatible PPU software stack, adapt a model and verify training. |

For a new model, give your agent the whole skill directory, including
`scripts/` and `references/`. A starting request for an offline port is

> Use ppu-model-onboarding to adapt our existing SFT entry point to the
> model in the local snapshot. Keep the current framework and precision.
> Implement the smallest change, test a case the old code gets wrong, and
> report what still needs weights or a PPU. Work offline on CPU only.

## Contribute

[Report an issue](https://github.com/flytiger-eco/sail-train-recipes/issues) · [Submit a recipe](CONTRIBUTING.md#submitting-pull-requests) · [Agent skills](skills/README.md) · [MIT license](LICENSE)
