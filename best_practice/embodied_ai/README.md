# Embodied AI on M890

Select a workload below. Each guide lists the required inputs, runtime and checks. The [performance report](performance/README.md) compares one device per platform. Check the workload and timing window before comparing speed or accuracy.

| Task | Recipe and entry point | What has been verified | What to prepare |
| --- | --- | --- | --- |
| A | [G1 rough terrain](EmbodiedAI.Isaac-Velocity-Rough-G1/README.md) | Velocity tracking with Newton and MuJoCo Warp. Three optional optimizations raised short-run throughput from 27,782 to 44,591 steps/s. | Build the image, run setup and start the default 16-update check. |
| B | [Humanoid AMP Walk](EmbodiedAI.Humanoid-AMP-isaac-sim/README.md) | Three paired training seeds, 4,096 environments and 1,024 updates. Both platforms recorded zero falls in 144 evaluations each. | Use the prepared Isaac Lab 3.1.0, PhysX, Kit and PyTorch 2.11 environment. |
| C | [OVRTX Gaussian Splats](EmbodiedAI.Gaussian-Splats/README.md) | Experimental Cycles and Warp quality path and fast RGB-D rendering. Image quality and speed depend on the selected path. | Prepare the external assets and renderer. Device validation of the relocated launcher remains open. |
| D | [Isaac Lab USD Camera](EmbodiedAI.USD-Camera-IsaacLab/README.md) | Accelerator PhysX, two software cameras and six outputs on three layouts. Contact outcomes and RGB still differ from native RTX runs. | Use the prepared Isaac Lab 3.0.0 PhysX and Kit environment, plus USD assets. The MJWarp comparison has its own entry point. |
| E | [GEAR-SONIC whole-body control](EmbodiedAI.GEAR-SONIC-NVlabs/README.md) | Two prepared runtimes completed 2,000 PPO continuation updates each. [G1, Teleop and SMPL results](EmbodiedAI.GEAR-SONIC-NVlabs/README.md#single-card-results). | Supply licensed inputs. The integrated build still needs a compatible USD schema and a clean installation test. |
| F | [SuperMimic](EmbodiedAI.SuperMimic-HybridRobotics/README.md) | Default standing task and [optional motion replay](EmbodiedAI.SuperMimic-HybridRobotics/replay/README.md). The [walking comparison](EmbodiedAI.SuperMimic-HybridRobotics/reports/walking/README.md) used a separate PyTorch 2.13 runtime. | The image pins PyTorch 2.10 and ships a standing clip. Provide the additional clips for walking, turning and jumping. |

![Single-device measurements relative to baseline](performance/overview.png)

Dockerfiles, patches and pinned dependencies live in [dockers](../../dockers/). Training results and prepared-runtime checks describe specific runs. A completed motion can still miss its target. The vision reports cover the tested scenes and list the remaining limitations.

[Measurement data](performance/pairs.csv) · [Training bottlenecks](performance/compute.md)
