# Embodied AI

This directory contains robotics simulation and embodied training recipes. Dockerfiles, build helpers, patches, and pinned dependencies live under the repository's `dockers/` directory. Usage instructions, setup entry points, and training entry points live here.

[Single-card measurements and optimization decisions](performance/README.md) · [Training bottlenecks and matrix replay](performance/compute.md) · [Paired data](performance/pairs.csv)

![Single-card speed relative to baseline](performance/overview.png)

| Recipe | Task | Hardware | Guide |
| --- | --- | --- | --- |
| EmbodiedAI.Humanoid-AMP-isaac-sim | Isaac Lab 3.1.0 Humanoid AMP Walk with PhysX and PyTorch 2.11. Single-device training and matched walking evaluation in a prepared runtime. | Zhenwu M890, single card | [Configuration and results](./EmbodiedAI.Humanoid-AMP-isaac-sim/README.md) |
| EmbodiedAI.Gaussian-Splats | Experimental software rendering of the OVRTX example with Cycles, Warp and Newton. Includes RGB-D checks and BVH timings. | Zhenwu M890, one or two cards measured | [Render and compare](./EmbodiedAI.Gaussian-Splats/README.md) |
| EmbodiedAI.GEAR-SONIC-NVlabs | GEAR-SONIC whole-body PPO continuation; integrated acquisition/build/launch candidate, end-to-end unverified; historical 2000-iteration runs and cross-card FAIL | Zhenwu M890, single card; offline checks need no card | [Build candidate and historical results](./EmbodiedAI.GEAR-SONIC-NVlabs/README.md) |
| EmbodiedAI.SuperMimic-HybridRobotics | SuperMimic-GenCoord-G1: G1 motion-tracking training | Zhenwu M890, single card | [Build and train](./EmbodiedAI.SuperMimic-HybridRobotics/README.md) |
| EmbodiedAI.Isaac-Velocity-Rough-G1 | Isaac-Velocity-Rough-G1: G1 rough-terrain velocity-tracking PPO | Zhenwu M890, single card | [Build and train](./EmbodiedAI.Isaac-Velocity-Rough-G1/README.md) |
| EmbodiedAI.USD-Camera-IsaacLab | Experimental headless dual-camera example using MJWarp and Newton Warp | Zhenwu M890, single card | [Run the camera example](./EmbodiedAI.USD-Camera-IsaacLab/README.md) |

Add future embodied recipes in separate subdirectories. Keep development acceptance workflows and full historical artifacts out of the training payload.
