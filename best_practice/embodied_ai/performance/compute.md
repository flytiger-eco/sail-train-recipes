# Where training time goes

[Performance index](README.md) · [Timings](pairs.csv) · [Shapes and errors](matrix-inputs.csv) · [Training traces](matrix-traces.csv) · [Operation counts](dispatch.csv)

**Keep the training precision and task settings.** M890 ran the twelve isolated matrix products 1.17–2.75 times as fast as baseline. The [training results](README.md) still show lower throughput on A, E and F. B lacks paired full training. These experiments point to different priorities for each workload.

| Workload | Evidence from training | Next experiment |
| --- | --- | --- |
| [A · G1](../EmbodiedAI.Isaac-Velocity-Rough-G1/README.md) | With all three options, collection averaged 2.120 s and learning 0.084 s per update. Learning occupied 3.8% of those two stages. | Time the physics solver and contact generation on identical trajectories. Retain overflow and reward checks. |
| [B · AMP](../EmbodiedAI.Humanoid-AMP-isaac-sim/README.md) | The earlier three-network FP32 forward test took 0.4383 ms on baseline and 0.3705 ms on M890. It excludes physics and learning. | Time complete rollouts and learner updates with the original discriminator and replay buffer. Repeat the behavior checks. |
| [E · WBC](../EmbodiedAI.GEAR-SONIC-NVlabs/README.md) | In historical runs, learning accounted for 0.693 s of the 1.286 s gap across collection and learning. | Separate reductions, copies and gradient checks from matrix time. Compare final tensors and motion tracking. |
| [F · SuperMimic](../EmbodiedAI.SuperMimic-HybridRobotics/README.md) | In the historical 1,024-environment late window, policy time was 1.1035 s on M890 versus 0.4936 s on baseline. Policy explains 81.5% of the summed time difference across the three logged phases. | Time steady graph replay in the policy learner, including the differentiable rollout. Check tracking, rewards and terminations across paired seeds. |

## Isolated matrix products

![Single-card matrix latency by shape and precision mode](matrices.png)

Each system ran the synthetic products in an isolated single-device container. The two panels use different scales. A and B use hidden-layer shapes. E includes forward, input-gradient and weight-gradient products. F includes a world model product and two policy learner products. The chart compares the same operation and mode across systems. The largest ratio was E's forward product with inner dimension 1,645. Its other three cases were 1.38–1.42 times as fast on M890.

Changing precision can change results. For B on M890, the sampled relative L2 error rose from 1.59e-6 in strict FP32 to 2.91e-4 with TF32 permitted and 2.92e-3 with BF16. These are errors on one product. They cannot predict policy quality.

### Reproduce the replay

Run `python3 matrix_replay.py > replay.csv` in this directory with one idle device visible, NumPy and a compatible PyTorch build. The [script](matrix_replay.py) reads [matrix-inputs.csv](matrix-inputs.csv). The recorded builds were Torch 2.11.0+cu130 on baseline and 2.10.0 on M890.

- Reset the CPU seed to 1337 per case. The SHA-256 covers the two original FP32 arrays and bias vector before transposes or casts. N uses the generated layout and T transposes it. Bias selects `addmm` instead of `mm`.
- Strict disables TF32 for FP32 matrix products. High allows it. BF16 uses BF16 inputs and output. Permission alone cannot identify the hardware instructions executed.
- Compare a regular 32 × 32 output sample with a CPU FP64 product of the original FP32 inputs. Relative L2 is the norm of the error divided by the reference norm.
- Exclude input creation, transfers and 12 warmups. Each latency is the median of seven stream-event intervals divided by 40 calls per interval. [Paired timings](pairs.csv) use the first run. An independent repeat reproduced all input hashes and each system's sampled errors. The largest absolute change in median latency was 1.21% on baseline and 0.564% on M890.

## What the M890 learners execute

Diagnostic runs used isolated containers, temporary instrumentation and the corresponding short-run settings. A temporary `TorchDispatchMode` recorded matrix shapes, strides and operand types around A's PPO update, E's individual PPO stages and F's two learners. Updates are numbered from one. Stream events surrounded each visible matrix operation. The tracer adds overhead, can observe overlapping work and misses operations inside fused kernels or captured graphs. Use event sums to locate work. Use uninstrumented runs for throughput.

The [trace table](matrix-traces.csv) reports work in trillions of operations using twice the product of batch, M, K and N. Scalar reads count `_local_scalar_dense` calls and can include CPU values. A blank count indicates a stage split by dtype. [Operation counts](dispatch.csv) show the ten most frequent PyTorch calls per stage and update. The stage total repeats on each row. Dispatch counts include views and other operations that may launch no device kernel.

### A · G1

The short diagnostic used Torch 2.10.0, seed 42, 4,096 environments and 24 steps for 16 updates with compact buffers, sparse inertia and mesh scheduling. Each sampled PPO update issued 440 FP32 matrix products. The event sums were 29.37 ms in update 8 and 29.31 ms in update 14, around 1.3% of the combined collection and learning intervals. The precision query returned no explicit TF32 setting, shown as a blank in the trace table. The A replay tests both settings separately.

The actor and critic weights changed and the checkpoint passed verification. No overflow flags were set across 3,072 physics substeps. Kit marked two Python warnings as errors, one about opacity and one about the shape color workaround. This short check does not test convergence.

### E · Whole-body control

The prepared runtime used Torch 2.7.0, seed 1337, 4,096 environments, 24 steps and 20 updates. The run continued from the release checkpoint with the full motion inventory available. It drew 1,018 distinct motions. Each sampled update issued **980 forward and 1,480 backward matrix products, all BF16**.

| Update | Forward products | Backward products | Learning | Collection + learning |
| --- | ---: | ---: | ---: | ---: |
| 8 | 141.29 ms | 232.31 ms | 1.768 s | 4.21 s |
| 14 | 141.33 ms | 232.10 ms | 1.743 s | 4.18 s |

Matrix event sums were about 8.9% of these updates. A simple serial estimate gives 4.7% more throughput if every measured product takes half the time and all other work stays fixed. This estimate ignores overlap and tracing overhead.

In a [separate profile](wbc-ppo.csv), backward took 843 ms of the 1,660 ms learner interval. The new trace counted 1,760 `_to_copy`, 800 `sum` and 640 `silu_backward` calls in each backward pass. The original gradient check and clipping stage made 2,760 scalar reads per update. Measure copies, reductions and synchronization directly before attributing the remaining time. Timing differences between the two runs cannot isolate an operator.

The motion draws, loaded motion list, logged reward, entropy, episode length, body and anchor errors matched the previous M890 cache-reuse run. All 55 policy and 17 value tensors matched exactly on reload. The process exited normally with 48 Kit error lines. The historical cross-device quality check still fails.

### F · SuperMimic

The standing-motion test used Torch 2.10.0, 64 environments, seed 42 and 801 iterations. The timings exclude graph capture and replay. Eager learner calls 2 and 3 each contained 1,130 BF16 world model products, plus 1,605 BF16 and 172 FP32 policy products. BF16 covered 97.0% of the combined logical matrix work. The policy learner also issued 116,793 multiplies and 69,917 adds per sampled call. A [separate replay profile](policy.md) measures policy graph stages and tests a reference motion cache.

The run collected 51,264 transitions with five positive learning windows. Four dynamics, ten actor and three critic weight matrices changed. The checkpoint reloaded and produced finite actions over 32 steps. Training logged 68 solver and 123 line-search warnings. The short run does not establish convergence or cross-device parity.

## Device counters

Two distinct exporter refreshes during E training reported device utilization of 88% and 92%, tensor pipeline activity of 5.68% and 5.48%, and DRAM activity of 3.91% and 3.78%. The exporter refreshed roughly every 30 seconds. Repeated reads of the same sample were excluded. These device-wide snapshots cannot measure sustained peak FLOP utilization or distinguish individual kernels.

Direct hardware counter collection was unavailable. Baseline denied profiler counter access. On M890 the profiling resource was busy while the monitoring exporter was active. Monitoring and permissions were left unchanged.
