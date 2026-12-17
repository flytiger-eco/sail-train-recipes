# Alpamayo on Zhenwu M890

| Model and training loop | Trainable parameters | Cards | Guide |
|---|---|---|---|
| Alpamayo 1.5 10B with AlpaGym | Diffusion expert and action projections. The VLM stays frozen. | 4 policy, 1 rollout, 1 renderer | [Build NuRec and run Flow-GRPO](alpamayo1.5/Alpamayo.AlpaGym/README.md) |
| Alpamayo 2 Super 34B | Stage-1 supervised VLM fine-tuning. The diffusion expert stays frozen. | 8 or 16 | [Build the SFT image and launch ZeRO-3](alpamayo2/Alpamayo2Super/README.md) |

The two recipes have separate images, dependency versions and checkpoint formats. Run the commands in each guide from the repository root unless indicated otherwise.
