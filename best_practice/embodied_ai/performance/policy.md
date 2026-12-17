# SuperMimic policy replay and reference motion caching

[Recipe](../EmbodiedAI.SuperMimic-HybridRobotics/README.md) · [Timing records](policy-runs.csv) · [Graph stages](pairs.csv) · [Larger run](policy-scale.csv) · [Checkpoint checks](policy-rollouts.csv)

**Keep the original loader as the default.** Precomputing the fixed motion improved M890 throughput by 35.7% with 64 environments. The independently trained cache checkpoint earned 1.68% less mean reward in short evaluations. One training seed cannot establish the cause or rule out a regression.

![Policy replay stages and direct versus cached reference motion on two systems](policy.png)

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

Throughput rose 21.6%. Body position error rose 0.90% and joint position error fell 0.36%. These are training metrics from separate runs. With both checkpoints evaluated through the original loader, mean reward fell from 0.050562 to 0.048691 (−3.70%) and terminations increased from 447 to 461. The cache-trained checkpoint evaluated through the cached loader scored 0.048527 with 469 terminations. Leave the cache opt-in pending paired training repeats and additional motions. This larger test covers M890 only.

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
