# Single-card performance and optimization log

[Recipe index](../README.md) · [Paired measurements](pairs.csv) · [Training bottlenecks](compute.md) · [F cache checks](cache.csv) · [D live trials](camera-live.csv) · [E cache checks](wbc-cache.csv) · [Plot source](plot.py)

![M890 speed relative to baseline for each measured workload](overview.png)

Each row compares one task on one device per system. Rates use M890 divided by baseline. Durations use baseline divided by M890. A larger percentage means higher speed. Software versions and host I/O can affect the result. Each row has its own timing window. Averaging percentages across tasks would give the wrong interpretation.

| Workload | baseline | M890 | Timing window |
| --- | ---: | ---: | --- |
| [A · Rough terrain](../EmbodiedAI.Isaac-Velocity-Rough-G1/README.md) | 165,194 steps/s | 27,782 → 44,591 steps/s | Standard reference. M890 standard and three options combined. Updates 3–14. |
| [B · Humanoid AMP](../EmbodiedAI.Humanoid-AMP-isaac-sim/README.md) | 162,434 steps/s | 139,146 steps/s | Updates 17–1,024, median across training seeds. [Walking accuracy](../EmbodiedAI.Humanoid-AMP-isaac-sim/README.md#walking-accuracy). |
| [C · Gaussian Splats](../EmbodiedAI.Gaussian-Splats/README.md) | 66.47 FPS | 19.84 FPS | Native RTPT vs software variant 1, 100 frames. Different outputs and image quality. |
| C · Same software | 22.88 FPS | 19.84 FPS | Same software renderer, variant 1, 100 frames. |
| C · Quality | 5.70 s | 20.25 s | Mean of five views. Cycles bridge and primary compositing only. |
| [D · Live PhysX](../EmbodiedAI.USD-Camera-IsaacLab/README.md#live-physx-results) | 21.54–25.36 ms | 2.77–3.22 ms | Three layouts, mean time per step for steps 11–100 including physics and both cameras. Different renderers and quality. |
| [D · Fixed poses](../EmbodiedAI.USD-Camera-IsaacLab/README.md) | 0.110 ms | 1.170 ms | Direct Warp update of two cameras on recorded poses. |
| D · Captured sensor | 0.0529 → 0.0676 ms | 1.1135 → 0.3581 ms | Sweep 2, 64 → 384 threads per block, fixed poses only. |
| [E · Whole-body control](../EmbodiedAI.GEAR-SONIC-NVlabs/README.md) | 36,296 steps/s | 23,696 steps/s | [Prepared runtime](../EmbodiedAI.GEAR-SONIC-NVlabs/README.md#training-throughput), 4,096 environments and updates 2–2,000. Motion sampling differed. |
| [F · SuperMimic](../EmbodiedAI.SuperMimic-HybridRobotics/README.md) | 5,505 steps/s | 5,820 steps/s | [Walking study](../EmbodiedAI.SuperMimic-HybridRobotics/reports/walking/README.md), 4,096 environments, two seeds, PyTorch 2.13, direct training, BF16 off. Blocks 2–150. |
| F · Including startup | 1,116.7 s | 1,273.2 s | Mean logged training time for the same walks, including the initial sample and first learning block. Excludes replay. |

The overview uses the fixed-pose D sensor test. The live D comparison measures the full step with different rendering paths. The largest observed center displacement between simulations was 202.28 mm. For E, the historical cross-device quality check remains failed. For F, faster steady training coincided with 359/384 completed starts on M890 and 370/384 on baseline. These studies use external prepared environments.

## Optimization decisions

- **F — Keep reference motion caching experimental.** With 64 environments, [precomputing the reference bodies](policy.md) improved M890 cycle throughput by 35.7%. The [paired repeats](policy.md#paired-training-repeats) at 1,024 environments measured +20.40% throughput and -0.05% evaluation reward. The [dynamic motion checks](policy.md#dynamic-motion-checks) measured +20.81% throughput on M890, reaching 64.0% of the original baseline. All three configurations had zero full completions at 300 iterations. In the [shared checkpoint test](policy.md#comparison-with-baseline-checkpoints), cached M890 differed from baseline by +0.07% in reward and -0.12% in body error. The default loader is unchanged.

- **A, B, E and F — Keep training precision unchanged.** In [twelve matrix tests](compute.md), M890 took less time than baseline on every shape and mode tested. Training includes other costs. Prioritize collection for A, measure the full loop for B, time copies and reductions for E and profile policy replay for F.

- **A — Keep the task-specific options separate.** Pool steps and collection plus learning time from the [short runs](../EmbodiedAI.Isaac-Velocity-Rough-G1/reports/short-check.csv). The standard run and reference each have one trial. Each optional configuration has two. The combined gain was 60.5% on M890. The buffer and collision checks apply to the tested terrain and rollout. The systems used different Torch and RSL-RL builds.
- **A — Reuse compilation artifacts for startup.** In a separate pair of 16-update tests with an experimental solver and a populated Warp cache, reusing the M890 SDK cache reduced process time from 159.45 to 67.34 s. Throughput at updates 3–14 changed from 51,553 to 51,223 steps/s. Keep these trials separate from the standard configuration above.
- **B — Check the full training loop.** M890 reached 68.8% of baseline throughput after the first update and 85.7% after 16 updates. See [the timing windows](../EmbodiedAI.Humanoid-AMP-isaac-sim/README.md#single-device-performance) and [the per-seed scores](../EmbodiedAI.Humanoid-AMP-isaac-sim/README.md#walking-accuracy).
- **C — Try variant 1 for the fixed view.** The M890 rate rose 26.66% over variant 0. Both systems preserved all five outputs in the eight checked phases. Variant 3 has small RGB differences. Keep native RTPT, the quality path and the software speed test separate.
- **D — Keep graph replay experimental.** The sensor test saved 4.87% of M890 latency. In a separate [block size study](../EmbodiedAI.USD-Camera-IsaacLab/README.md#kernel-block-size-trials), 384 threads reduced M890 sensor replay time by 67.8% but increased live step time by 0.91%. The optional 256-thread setting reduced live step time by 1.16%. Same-pose outputs matched. Keep the default at 64.
- **E — Reuse the SDK cache for short jobs.** A [20-update repeat](../EmbodiedAI.GEAR-SONIC-NVlabs/README.md#sdk-cache-reuse-on-the-prepared-runtime) on M890 took 264 s versus 525 s. Final model tensors matched. The last 15 updates gained 0.41% in throughput. Kit errors remain.
- **D — MJWarp comparison only.** The [older live trials](../EmbodiedAI.USD-Camera-IsaacLab/README.md#live-physics-and-host-affinity) found changes under 0.3% with smaller constraint buffers or local CPU placement. The solver still dominates step time.
- **E — Keep gradient batching optional.** In the [short trials](../EmbodiedAI.GEAR-SONIC-NVlabs/README.md#host-affinity-and-gradient-checks), local CPU and memory placement improved M890 throughput by 0.79–1.54%. With local placement, batched checks saved 1.42–1.96% of learning time and gained 0.62–1.01% in throughput versus the two local controls. The historical quality gate remains failed.
- **F — Reuse caches as an option.** See the [short training experiment](../EmbodiedAI.SuperMimic-HybridRobotics/README.md#compilation-cache-experiment). Compilation dominates the first learning window. The fourth policy update remains expensive. On M890 the seed-42 repeat reduced process time 78.1%. After matching initial model tensors, the three-seed evaluation found no reward loss on this short test. Repeated training is still needed for a quality decision.

## Reading and reproducing the figures

Run `python3 plot.py` in this directory with Matplotlib and Pillow installed. The overview reads the [AMP seed timings](../EmbodiedAI.Humanoid-AMP-isaac-sim/reports/walk/timing.csv) and [walking runs](../EmbodiedAI.SuperMimic-HybridRobotics/reports/walking/runs.csv). The other inputs include [motion-training.csv](motion-training.csv), [motion-evaluations.csv](motion-evaluations.csv), [policy-paired.csv](policy-paired.csv), [pairs.csv](pairs.csv), [wbc-cache.csv](wbc-cache.csv) and [wbc-ppo.csv](wbc-ppo.csv). It uses no device or network. Each case stores aggregate values. Sample counts refer to frames, updates or logged rows per run. For a duration, the count is one process per trial. F policy graph and replay cycle rows use nine post-capture updates. GEMM rows use 280 calls per case. Each reported time is the median of seven group means. The historical F rows average three seeds equally. The E phase rows average two seeds equally. D sensor means pool four groups of 100 updates. The earlier D replay series was collected independently.

When testing an optimization, change one option at a time. Use an idle card, a fresh container and the same task inputs. Record software versions, cold and reused cache state, timer boundaries and device synchronization. Check every required output before reporting a speed gain. For stochastic learning, repeat with paired seeds and compare task metrics against run-to-run variation. Keep a failed or missing quality check visible even when the measured run is faster.
