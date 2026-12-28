# SuperMimic policy replay and reference motion caching

[Recipe](../EmbodiedAI.SuperMimic-HybridRobotics/README.md) · [Timing records](policy-runs.csv) · [Graph stages](pairs.csv) · [Larger run](policy-scale.csv) · [Checkpoint checks](policy-rollouts.csv)

**Keep the original loader as the default.** Precomputing the fixed motion improved M890 throughput by 35.7% with 64 environments. The independently trained cache checkpoint earned 1.68% less mean reward in short evaluations. The [paired follow-up](#paired-training-repeats) checks training variability at 1,024 environments. The [dynamic motion study](#dynamic-motion-checks) adds held-out clips and first-episode completion.

![Policy replay stages and direct versus cached reference motion on two systems](policy.png)

For 4,096 environments and 1,501 sampling iterations, see the [four-motion study](../EmbodiedAI.SuperMimic-HybridRobotics/reports/four-motions/README.md). It reports common-evaluator completion, world-space drift and optional Torch compilation. Its training budget differs from the short runs below.

## Dynamic motion checks

**At 300 iterations, none of the three configurations completed a clip from the start.** The additional runs cover walking, turning and jumping. Caching increased M890 training throughput by 20.81%. Small changes in short-rollout rewards did not predict uninterrupted tracking.

![Training rates by system and held-out tracking differences on M890](motion-comparison.png)

| Motion | baseline original steps/s | M890 original steps/s | M890 cached steps/s | M890 gain | Cached M890 / original baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk | 11,019 | 5,614 | 6,790 | +20.94% | 61.6% |
| Turn | 10,401 | 5,619 | 6,796 | +20.94% | 65.3% |
| Jump | 10,348 | 5,593 | 6,743 | +20.55% | 65.2% |
| **Mean** | **10,589** | **5,609** | **6,776** | **+20.81%** | **64.0%** |

Rates average the last 15 logged intervals of each run, then the two training seeds. The final column uses the original baseline loader throughout. [Training records](motion-training.csv) include separate process durations. The first baseline run used a network-mounted Python environment. Later runs used a local copy. Startup is excluded from the rate comparison. The two baseline walk trials differed in collection time (350 and 244 ms per interval). Both are included.

Mean milliseconds per logged interval cover ten simulation steps per environment and one update of each learner. Collection and policy learning account for most of the speedup.

| Phase | baseline original | M890 original | M890 cached | M890 time change |
| --- | ---: | ---: | ---: | ---: |
| Collection | 332.8 | 503.0 | 368.1 | -26.81% |
| Policy learning | 493.9 | 1095.9 | 916.2 | -16.39% |
| World model learning | 141.8 | 226.9 | 226.9 | +0.02% |

### Tracking quality

Percentages compare the mean across cached M890 checkpoints with the corresponding original M890 mean. Both used the original loader at evaluation. Each held-out clip features a different performer from the training clip. The body metric averages distances to reference body positions after aligning horizontal position and yaw. The anchor metric measures world-space torso distance. The joint metric is the norm of the 29 joint angle differences. Lower errors are preferable.

| Motion | Training clip reward | Held-out reward | Held-out body error | Held-out joint error | Held-out anchor error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk | -0.66% | +0.11% | -1.37% | +1.17% | +0.58% |
| Turn | -1.48% | -0.43% | +2.36% | -0.02% | -0.18% |
| Jump | +0.20% | +0.20% | +0.01% | -0.78% | +1.21% |

The largest increase in mean body error occurred on the held-out turn. Mean body error changed from 133.0 to 136.2 mm. It increased by 2.32% and 2.40% in the two seed pairs. Walking joint error increased in both pairs. Two training seeds per motion cannot establish equivalence or isolate the cause of either change. On the training clips, reward increased on all three motions with seed 42 and decreased on all three with seed 1337.

Across motions, the held-out mean reward changed by -0.07% and mean body error by +0.10% on M890. For context, mean held-out body errors on the original baseline, original M890 and cached M890 were 162.5, 162.1 and 162.3 mm. Cross-system differences include the software and device changes.

### Comparison with baseline checkpoints

**The short-run completion outcome matched baseline.** A new test isolates execution differences by loading the same six baseline checkpoints on both systems. The clips, actor, critic and world model files matched by SHA256. Each system replayed the held-out clips in 64 environments for 128 steps with three evaluation seeds per checkpoint. This required no additional training.

The table compares M890 with caching to a fresh original baseline replay. Each policy drove its own simulation. Percentages use the ratio of means over paired runs. A positive error change indicates less accurate tracking.

| Motion | Reward change | Body error change | Joint error change | Anchor error change |
| --- | ---: | ---: | ---: | ---: |
| Walk | +0.28% | -0.33% (-0.63 mm) | -0.18% | -0.48% |
| Turn | -0.15% | +0.18% (+0.24 mm) | -0.17% | -0.42% |
| Jump | +0.13% | -0.11% (-0.18 mm) | -0.09% | +0.43% |
| Mean | +0.07% | -0.12% (-0.19 mm) | -0.15% | -0.18% |

Mean body error was 162.30 mm on baseline and 162.11 mm on cached M890. The turn gap was +0.24 mm with shared weights, compared with +1.31 mm for independently trained cached M890 and baseline policies. Across all motions, the earlier baseline replay itself differed from the new baseline replay by 0.20 mm in mean body error and 0.18% in mean reward. Two repetitions cannot define an equivalence threshold. Individual trajectories diverged, and the largest absolute anchor error change in a paired evaluation was 3.45%.

**Fixed observations.** At steps 0, 16, 64 and 127, save the original M890 policy inputs and actions. Feed the same history and goal tensors to both actors using the same checkpoint. The 72 batches contained 133,632 action values. The original and cached M890 runs matched exactly on these inputs. Against baseline the relative L2 difference was 0.0415% and the maximum absolute action difference was 0.000926. This check isolates the actor. It bypasses observation generation and physics.

In the [paired replay records](motion-replay.csv), `first` is the previous baseline roll-out, `base` the new baseline replay, `direct` the original M890 loader and `cache` the cached M890 loader. Fixed-input errors use original M890 actions as the common reference. Compute relative L2 as the square root of summed squared error divided by summed baseline output energy, with the division inside the square root.

### First episode from the start

The [evaluation records](motion-evaluations.csv) separate two tests. Short evaluations sample starting frames and allow resets during 128 steps. Each row averages 64 environments at one evaluation seed. Position errors are measured before each action. The last columns report a separate first episode per environment with start sampling and the usual reset perturbations.

For each configuration, **0 of 1,152 attempts on training clips and 0 of 1,152 attempts on held-out clips** reached the end without a tracking failure. The torso height error exceeded 0.25 m in 6,911 of 6,912 first episodes. Two attempts triggered the orientation limit, including one that also exceeded the height limit. Mean time to the first termination on held-out clips follows.

| Motion | baseline original | M890 original | M890 cached |
| --- | ---: | ---: | ---: |
| Walk | 0.93 s | 0.92 s | 0.94 s |
| Turn | 0.68 s | 0.68 s | 0.69 s |
| Jump | 0.52 s | 0.53 s | 0.52 s |

A successful attempt must reach the motion end condition without a simultaneous height or orientation failure. The start reset loads frame zero and advances the first target to frame one. Reaching the final target takes 498 steps at 50 Hz. Each attempt counts only until the first termination. Resets after that point cannot improve the count. These are short training runs. Keep caching optional and evaluate longer training before deciding on deployment.

### Inputs and protocol

Use separately obtained LAFAN-G1 recordings retargeted by Unitree. These short windows exercise the cache. The full recordings exceed its frame limit and use the original computation. The table lists file stems between `LAFAN_` and `_0_-1.npz` and zero-based ranges with exclusive stops. No motion data or checkpoints are bundled with these measurements.

| Motion | Training file | Frames | Held-out file | Frames |
| --- | --- | --- | --- | --- |
| Walk | walk1_subject1 | 0–300 | walk2_subject4 | 6600–6900 |
| Turn | walk1_subject1 | 2400–2700 | walk3_subject2 | 4800–5100 |
| Jump | jumps1_subject1 | 1800–2100 | jumps1_subject2 | 3600–3900 |

1. Verify the 29 joint names and order against the pinned mjlab converter. Write 300 frames of pelvis XYZ, pelvis quaternion reordered from wxyz to xyzw and joint angles to CSV. Call `mjlab.scripts.csv_to_npz.MotionLoader(path, 30., 50., device="cpu").arrays()` and save with `numpy.savez`. Each result has 499 frames. Verify positions, joints and rotations at shared timestamps. Both systems used identical clip bytes.
2. Pass the training clip to `SuperMimic-GenCoord-G1` with `--motion-file`, 1,024 environments, 300 iterations, save interval 299 and training seeds 42 and 1337. Use one motion per run. Keep the standard standing input unchanged. Each M890 pair uses one card and separate containers with matched compilation caches. Reverse the loader order for the second seed. Only the cache arm mounts the [optional overlay](#reproduce-the-optional-loader-test). The exact reference check passed on every cached run.
3. Initial checkpoint hashes matched within each M890 pair. Across systems, only normalization statistics differed in the initial tensor checks. Torch was 2.13 on baseline and 2.10 on M890. All runs updated actor, critic and world model weights. Solver and line-search warnings persisted.
4. Restore all three components with the original loader. Evaluate each checkpoint on its own clip and its held-out counterpart using seeds 42, 1337 and 2026. Use 64 environments, reseed and reset before each test and initialize the simulation history. For the first-episode test, set both runner and motion sampling to `start` and retain the first termination flags per environment. Evaluation seeds share checkpoints. There are 18 independent training runs. The baseline first-episode evaluations reused a process across fresh runners. M890 used separate processes. Initial observation hashes matched within each system, clip, sampling mode and evaluation seed.

## Paired training repeats

**The earlier 3.70% reward drop did not repeat consistently.** Across [twelve M890 runs](policy-paired.csv), mean reward changed from 0.047660 to 0.047634 (-0.05%). Throughput changed from 5,583 to 6,722 steps/s (+20.40%). This follow-up uses a fresh set of runs and excludes the earlier pilot.

![Individual M890 training repeats for reward and throughput](policy-paired.png)

| Training seed | Original reward | Cached reward | Change | Original repeat gap | Cached repeat gap | Steps/s change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.049706 | 0.049979 | +0.55% | 1.24% | 0.56% | +20.14% |
| 1337 | 0.048364 | 0.048674 | +0.64% | 0.88% | 1.07% | +20.47% |
| 2026 | 0.044908 | 0.044248 | -1.47% | 3.75% | 1.14% | +20.61% |

Each row averages two runs per loader. A repeat gap is the absolute difference between two rewards divided by their mean. Changes use the original mean as denominator. The three training seeds receive equal weight. The 36 evaluations share twelve checkpoints and should not be counted as 36 independent training runs.

The largest original repeat gap was 3.75% at seed 2026. The pilot used seed 42, whose original repeat gap was 1.24%. That comparison cannot explain the whole pilot difference.

Body position error increased for all three training seeds. Mean body position error changed by +0.56% and joint position error by -0.68%. The mean count of done events per checkpoint across three evaluations changed from 449.0 to 454.8. A done event may reflect a timeout or another termination condition. These results cover a single standing clip. Three training seeds cannot establish quality equivalence across motions.

### Repeat protocol

- Hold one physical card fixed per seed. Run two pairs in opposite order in separate single-card containers. Use the reference cache setup below with 1,024 environments, 300 iterations, save interval 299 and the listed training seed. Use the same prepared compilation cache and check all three initial checkpoint hashes within each seed. The original and cache loaders share a motion file and training entry point.
- Exclude one seed 42 cache run after observing another process on its device. Replace it on the same card after the final original run. The order column records the resulting gap. Different seed groups ran concurrently, so compare loaders within each group.
- Average the last 15 logged intervals for throughput and training metrics. Reload every checkpoint with the original loader and evaluate seeds 42, 1337 and 2026 over 128 steps in 64 environments. Initial state hashes matched across all runs for each evaluation seed. All retained runs produced finite rollouts with changed dynamics, actor and critic weights. Solver and line-search warnings persisted.

### Locating numerical variation

1. **Policy update.** Restore one original checkpoint, start fresh optimizers and sample fixed batches of 4,096 starting states. Compare an eager policy update over 32 imagined steps after reseeding. Rotate the first batch across three fresh processes and start one process with the cache. The first call differed from both its own repeat and the alternate loader in each process. Across eight subsequent batch comparisons, all 242 recorded tensors per comparison matched exactly, including actions, rewards, states, termination probabilities, logged metrics, available gradients and updated parameters. The eight corresponding same-loader comparisons also matched. This isolates one learner update outside graph replay.
2. **Action replay.** Feed exactly the same 128 recorded actions per environment to the original loader again and to the cached loader. Initial observations, motion times, simulation context, positions and velocities matched. In all three evaluation seeds the original replay already differed in state after step one. [Recorded differences](policy-replay-checks.csv) use one-based step numbers and blank entries when no difference occurred.
3. **Reset propagation.** Compare 23 simulator and model fields around the reset call to `sim.forward()` in fresh processes. Before the call only the constraint force array differed. In a separate diagnostic, zero this array just before the call. All 23 sampled fields then matched on entry. Generalized acceleration and constraint force still differed on return, even between two original runs. The reset columns give maximum absolute differences, including the cleared-array diagnostic. No training run cleared this array.

The original simulation shows numerical variation independently of motion caching. These probes do not identify a specific kernel or determine how much of the final reward difference came from simulation. Keep the overlay experimental.

## Timing comparison

The cache stores the positions, quaternions and linear and angular velocities of the tracked bodies in the reference clip. The original loader computes them from root and joint states on every lookup. The candidate still computes the predicted bodies with gradients, advances the same clip indices and keeps the original policy, world model, critic, reward and termination rules.

| 64 environments | baseline steps/s | M890 steps/s | M890 relative speed |
| --- | ---: | ---: | ---: |
| Both original | 2,594 | 1,398 | 53.9% |
| Both cached | 4,789 | 1,897 | 39.6% |
| Original baseline and cached M890 | 2,594 | 1,897 | 73.1% |

The last row compares different implementations. With both systems cached, baseline gained 84.6% and the relative gap widened. On M890 collection fell from 6.002 to 4.257 s per cycle and policy time fell from 1.097 to 0.918 s. World model time stayed close to 0.223 s.

Each run used one device in an isolated container, the same 499-frame standing clip, seed 42, 2,081 simulation iterations and 133,184 transitions. A cycle covers 160 steps across 64 environments and one update of each learner. Sum all 16 ten-step log intervals per cycle, including intervals without a learner update. Divide 92,160 transitions by the sum of collection and both learner times in cycles 5–13. These rates exclude startup and shutdown. The separate process times include imports and logging and are sensitive to filesystem latency.

The first three learner calls run eagerly. The fourth includes graph capture and first replay. It took 51.16 s for the original M890 policy and 32.52 s with cached references. All timing runs started from separate copies of the same per-system compilation cache. Torch versions were 2.13 on baseline and 2.10 on M890. Both used Warp 1.17 and disabled TorchDynamo.

### Larger environment count

Two additional M890 runs used 1,024 environments for 300 iterations with seed 42. The [last 15 logged intervals](policy-scale.csv) cover iterations 150–290 at a stride of ten. Each interval includes ten simulation steps per environment and one learner update. The original collection interval shrank with more environments because each update still uses 10,240 transitions.

| Metric | Original | Reference cache |
| --- | ---: | ---: |
| Mean logged steps/s | 5,564 | 6,766 |
| Collection per interval | 513.7 ms | 369.5 ms |
| Policy per interval | 1,099.7 ms | 917.1 ms |
| World model per interval | 227.0 ms | 226.9 ms |
| Mean episode reward | 2.3267 | 2.3040 |
| Mean episode length | 48.85 | 48.72 |
| Body position error | 0.33915 | 0.34219 |
| Joint position error | 1.9704 | 1.9634 |

Throughput rose 21.6%. Body position error rose 0.90% and joint position error fell 0.36%. These are training metrics from separate runs. With both checkpoints evaluated through the original loader, mean reward fell from 0.050562 to 0.048691 (−3.70%) and terminations increased from 447 to 461. The cache-trained checkpoint evaluated through the cached loader scored 0.048527 with 469 terminations. See the paired repeats above for the follow-up. This larger test covers M890 only.

### Where the original policy spends time

Temporary instrumentation placed 234 timing events inside the policy graph, including the endpoints. The 233 consecutive intervals were summed by stage and averaged over replays 5–13. Results include event overhead. The right panel uses independent, uninstrumented training runs.

| Stage | baseline ms | M890 ms | Share of the graph time gap |
| --- | ---: | ---: | ---: |
| Actor backward | 250.75 | 560.16 | 51.5% |
| Tracking reward and predicted body kinematics | 83.30 | 195.32 | 18.6% |
| Reference command and sensor updates | 81.56 | 187.03 | 17.5% |
| Remaining stages combined | 77.90 | 152.04 | 12.3% |

The actor bar covers forward evaluation of the policy. Dynamics includes joint state construction. Critic combines targets and training. Other includes reset, termination, observations, returns, bootstrap, gradient management, actor optimizer and summary. Each original policy rollout spans 32 imagined steps. The device totals were 493.51 and 1,094.56 ms.

### Other M890 trials

- Restricting the container to CPUs on the local NUMA node changed throughput by +0.03%. Keep the default CPU placement.
- Reusing each hinge's sine, cosine and joint velocity reduced policy latency by 8.16% but raised cycle throughput by only 1.30% against its own control. On three random batches of 4,096 G1 states, all four forward outputs matched. The maximum relative L2 change across six input gradients was 5.51e-8. The change affects gradient accumulation order and was excluded from the cache experiment.

## Quality checks

All runs updated the dynamics, actor and critic weights, reloaded the checkpoints and produced finite actions. Solver and line-search warnings remained. The [run table](policy-runs.csv) separates matched trials by device pair. Pair 1 covers the loader and CPU trials. Pair 2 covers the arithmetic trial on a different M890. Per-system starting checkpoint file hashes matched within each 64-environment series.

Each evaluation used 64 environments and 128 steps per seed, in order 42, 1337 and 2026. In the first pair the original and cache-trained models both used the original loader for evaluation. Mean rewards were 0.048074 and 0.047265 with 474 terminations each. The cache-trained model scored lower on all three seeds. These seeds vary evaluation only.

A separate test used one fixed original checkpoint for two evaluations per loader. Initial states matched for each seed. Even two original evaluations produced different trajectory hashes. Mean rewards were 0.046677 and 0.046591 with the original loader, and 0.046640 and 0.046351 with the cache. This test cannot establish equivalent closed-loop behavior.

In [rollout records](policy-rollouts.csv) the original checkpoint is the pair 2 reference for repeat tests and arithmetic reuse. The control checkpoint is the pair 1 reference for cache training and CPU placement. Larger runs use their own original checkpoint. Match columns compare hashes against the corresponding original evaluation at the same seed.

## Reproduce the optional loader test

Complete [setup](../EmbodiedAI.SuperMimic-HybridRobotics/README.md) first. Use an idle device and a new container for each run. The [helper](reference_cache.py) checks the pinned loader digest and writes a new file. The command below uses the recipe's default workspace layout and physical device zero. It leaves both source trees intact.

```bash
(
set -eu
recipe=best_practice/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics
loader="$WORKROOT/ppu_work/customer_scope/mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py"
trial=$(mktemp -d)
python3 "$recipe/../performance/reference_cache.py" "$loader" "$trial/commands.py"
cid=$(docker run -d --rm --network none --shm-size 8g \
  --device=/dev/alixpu --device=/dev/alixpu_ctl --device=/dev/alixpu_ppu0 \
  -v "$WORKROOT:$WORKROOT" -v "$trial/commands.py:$loader:ro" \
  "$IMAGE" sleep infinity)
trap 'docker stop "$cid" >/dev/null' EXIT
CONTAINER="$cid" GPU=0 NUM_ENVS=64 MAX_ITERS=2081 SAVE_INTERVAL=2080 \
  SUPERMIMIC_ENV_SEED=42 RUN_NAME=reference_cache \
  bash "$recipe/train_EmbodiedAI.SuperMimic-HybridRobotics.sh"
)
```

For the control, omit the loader bind mount and use a distinct run name. Match cache state between trials. Only use immutable reference arrays. Each loader instance keeps a device-local table for at most 4,096 frames. Longer sequences retain the original computation. Check the verification line at startup. The example used 363,272 bytes and matched every frame exactly when tested with 64 and 4,096 indices. A separate synthetic test varied root and joint inputs over 1, 499, 4,096 and 4,097 frames. All four outputs matched exactly for full, repeated and multidimensional lookups, including fallback at 4,097 frames. This tests indexing and kinematics only.
