# SAIL Training Recipes

Performance tuning recipes and best practices for training large models and embodied AI workloads on Zhenwu AI accelerators.

> **Branch note:** `master` only carries stable, validated performance results. The latest performance numbers are updated continuously on the [`dev`](https://github.com/flytiger-eco/sail-train-recipes/tree/dev) branch — see the [dev README](https://github.com/flytiger-eco/sail-train-recipes/blob/dev/README.md) for the newest results.
>
> **Embodied AI:** The SuperMimic recipe and future embodied AI recipes are maintained on the [`EmbodiedAI`](https://github.com/flytiger-eco/sail-train-recipes/tree/EmbodiedAI) branch. See the [embodied AI index](./best_practice/embodied_ai/README.md) for available recipes.

```text
sail-train-recipes/
├── dockers/              # Dockerfiles and patches for SAIL training images
└── best_practice/        # Model training/tuning and embodied AI recipes
    ├── cosmos3/
    ├── embodied_ai/
    │   ├── EmbodiedAI.Humanoid-AMP-isaac-sim/
    │   └── EmbodiedAI.SuperMimic-HybridRobotics/
    ├── qwen3.5/
    ├── qwen3Omni/
    └── wan2.2/
```

## Supported Models

| Model Family | Path | Description |
|--------------|------|-------------|
| Qwen3.5 | [`best_practice/qwen3.5`](./best_practice/qwen3.5) | Qwen3.5-VL dense (2B/4B/9B/27B) / MoE (35B-A3B) MFU tuning; Qwen3.5-35B-A3B GoLongRL long-context (32k-256k) GRPO RL (slime 0.4.0 / verl 0.9.1, chunkwise GDN CP) on 8x M890. |
| Cosmos3 | [`best_practice/cosmos3`](./best_practice/cosmos3) | Official source plus M890 Nano/Super training changes. |
| WAN 2.2 5B | [`best_practice/wan2.2`](./best_practice/wan2.2) | M890 TI2V full-parameter training recipe. |
| Qwen3-Omni | [`best_practice/qwen3Omni`](./best_practice/qwen3Omni) | Qwen3-Omni-30B-A3B thinker-only training (single / multi-node). |
| Embodied AI / Humanoid AMP-Walk | [`EmbodiedAI.Humanoid-AMP-isaac-sim`](./best_practice/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim/README.md) | Official IsaacLab Humanoid AMP-Walk with rebuilt PhysX on a single M890; Docker-to-training workflow and historical 4096 × 80000 results. Walking-effect gates remain unmet; migrated-image end-to-end acceptance is pending. |
| Embodied AI / SuperMimic | [`EmbodiedAI.SuperMimic-HybridRobotics`](./best_practice/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics/README.md) | HybridRobotics SuperMimic G1 motion-tracking training on a single M890; Docker, setup, and training instructions, plus historical M890 / RTX 5090 training and performance curves. |

## Contributing

Contributions are welcome. If you have a new model recipe, Dockerfile, or tuning result:

1. Add the script or Dockerfile under the appropriate folder.
2. Add or update the `README.md` in the model folder with usage details.
3. Update the supported-models table in this README with a link to the new folder.
4. Open a pull request with a concise description of the Zhenwu AI accelerator variant and performance notes.

See [CONTRIBUTING.md](./CONTRIBUTING.md) for the full contribution guide.

## License

This repository is released under the [MIT License](./LICENSE). Individual scripts retain their upstream licenses.
