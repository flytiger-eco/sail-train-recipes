# SuperMimic on four G1 motions

**Report position error alongside completion.** In the original seed-42 comparison, the two policies finished the same number of held-out turns, yet their average world-space anchor errors differed by 1.28 m. On M890, compilation at least tripled steady throughput on four walking seeds. Held-out completion fell on three and rose on one. The [fixed-order comparison](#fixed-order-policy-comparison) separately evaluates frozen policies and measures horizontal drift.

![Single-device training speed and completed episodes for each motion](comparison.png)

## How to read the comparison

Each column identifies where the policy was **trained**. Both policies run on one M890 evaluator unless marked otherwise. Each row uses 64 starts for each of three evaluation seeds (42, 1337 and 2026). The paired scorer checks hashes of the initial state, raw simulator actor observation, foot friction, base center of mass and encoder bias. A mismatch invalidates a paired comparison.

Each policy learned one motion. A seen clip is the training input. A held-out clip is a different recording of the same motion. Standing has only a seen clip. The main comparison uses one training run per device and motion with seed 42. The 192 starts measure variation at replay time. They do not represent 192 independent training runs.

| Motion | Seen, baseline | Seen, M890 | Held out, baseline | Held out, M890 | Held-out anchor error, baseline | Held-out anchor error, M890 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stand | 192 | 192 | — | — | — | — |
| Walk | 192 | 190 | 182 (94.79%) | 175 (91.15%) | 1.023 m | 1.180 m |
| Turn | 192 | 192 | 191 (99.48%) | 191 (99.48%) | 2.766 m | 4.050 m |
| Jump | 189 | 189 | 179 (93.23%) | 156 (81.25%) | 0.854 m | 1.290 m |

- A completion reaches the motion end without a height or orientation failure. The original termination checks use a vertical anchor error limit of 0.25 m and an orientation function threshold of 0.8. Count the recorded termination flags even on action 498.
- Anchor error is the 3D distance between reference and simulated anchors in world coordinates. Errors use pre-action samples up to the shorter episode in each pair, then give each start equal weight. Relative body error and joint-vector L2 error are separate columns in [accuracy.csv](accuracy.csv).
- On the held-out turn, 190 starts succeeded for both policies, one for M890 only and one for baseline only. A repeat of the standing replay produced 191 baseline and 192 M890 completions. The aggregate counts have some run-to-run variation.

### Where the jump failed

Replaying the same weights on a second evaluator kept a similar gap. Initial state and observation digests matched within each evaluator and differed across evaluators. Compare aggregates across devices. This experiment alone cannot attribute the difference to a training device or a simulator implementation.

| Evaluator | Trained on | Finished / 192 | Failed on actions 1–150 | 151–448 | 449–498 |
| --- | --- | ---: | ---: | ---: | ---: |
| M890 | baseline | 179 | 11 | 0 | 2 |
| M890 | M890 | 156 | 17 | 0 | 19 |
| baseline | baseline | 179 | 12 | 0 | 1 |
| baseline | M890 | 158 | 16 | 2 | 16 |

Every failed episode tripped the height check. One also tripped the orientation check. In the last second the M890 evaluator recorded 19 versus 2 failures, accounting for 17 of the 23 excess failures. The baseline evaluator recorded 16 versus 1. These counts identify when to inspect height and contact forces. They do not identify the cause.

### How stable is the jump result?

![Jump completion and position tracking across three training comparisons](jump.png)

Each row below compares both policies on the same M890 device with matched inputs. Replay used the same three evaluation seeds throughout. The original seed-42 M890 run and its retraining ran on different physical cards. This comparison includes both training variation and any card effects.

| Training and replay | M890 finished | baseline finished | M890 anchor error | baseline anchor error | Last-second failures, M890 / baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original seed 42 | 156 | 179 | 1.290 m | 0.854 m | 19 / 2 |
| Same two checkpoints replayed again | 154 | 178 | 1.286 m | 0.855 m | 17 / 2 |
| Retrain M890 with seed 42, reuse baseline | 174 | 176 | 1.357 m | 0.842 m | 5 / 4 |
| Retrain both with seed 43 | 159 | 188 | 1.187 m | 0.895 m | 0 / 0 |

**The timing of failures changed with training.** With seed 43, every failure occurred within the first 116 actions. The M890 policy failed 33 times and the baseline policy failed four times. The baseline policy finished all 159 starts that M890 finished and 29 more. A change aimed only at the end of the jump would miss this case.

The smaller completion gap in the repeated seed-42 run still came with a 0.515 m gap in mean anchor error. Do not select a checkpoint by completion alone. Neither two seeds nor one additional run separate hardware, software and training variability. The repeated replay of the original weights and the seed-43 comparison also verified the first actor input tensors (`history` and `goal_motion`) independently of the raw observation. See [jump-repeats.csv](jump-repeats.csv) for paired counts, timing and errors. Blank timing cells denote a replay or an existing run listed in [training.csv](training.csv).

### Why standing needs a position check

![Opposite horizontal motion with a stationary XY reference during play resets](stand.png)

A separate play-reset replay removed the random initial pose and velocity offsets. The XY target stayed fixed and both policies finished all 192 starts. At 9.94 s their mean signed X errors were +4.257 m for M890 and −3.884 m for baseline. Mean horizontal distances were 4.315 m and 3.898 m, while mean absolute height errors were only 27 mm and 32 mm. Horizontal displacement does not trigger the height check. The task can complete without meeting a stationary tracking requirement. See the [time series](stand.csv).

## Single-device training speed

The opt-in comparison uses 4,096 environments and 1,501 sampling iterations (6,148,096 transitions). Steady throughput divides the 6,103,040 transitions in learning blocks 2–150 by the sum of the logged `Iteration time` values for those blocks. Initial sampling and the first learning block are separate. Elapsed times include startup, learning and saving within the training process. They exclude setup and replay.

| Motion | baseline steps/s | M890 steps/s | M890 / baseline | baseline elapsed | M890 elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stand | 4,977 | 5,744 | 115.4% | 23.22 min | 18.06 min |
| Walk | 6,377 | 5,859 | 91.9% | 17.93 min | 17.70 min |
| Turn | 6,119 | 5,547 | 90.7% | 18.64 min | 18.68 min |
| Jump | 6,189 | 5,507 | 89.0% | 18.61 min | 18.80 min |

With training seed 43, jump throughput was 5,581 steps/s on M890 and 6,264 on baseline (89.1%). Elapsed times were 18.57 and 18.27 min respectively. The additional seed-42 M890 run measured 5,668 steps/s. All three follow-up runs used the opt-in launcher with compilation disabled.

### Optional Torch compilation for walking (training seed 42)

| Metric | baseline direct | baseline compiled | M890 direct | M890 compiled |
| --- | ---: | ---: | ---: | ---: |
| Initial sample (s) | 0.15 | 21.09 | 0.20 | 26.94 |
| First learning block (s) | 6.41 | 223.26 | 6.16 | 393.42 |
| Steady steps/s | 6,377 | 30,321 | 5,859 | 18,222 |
| Elapsed (min) | 17.93 | 12.49 | 17.70 | 14.36 |
| Seen completions | 192 | 191 | 190 | 192 |
| Held-out completions | 182 | 186 | 175 | 155 |

On M890, steady throughput rose **3.11×** and elapsed training time fell **18.9%**. The policy update fell from 5.171 to 0.727 s per steady block. The compiled M890 rate was 60.1% of the compiled baseline rate. Component timings in [training.csv](training.csv) round independently.

With compilation off for all replays, both M890 policies finished 142 of the same held-out starts. The direct policy alone finished 33, the compiled policy alone finished 13 and neither finished 4. Of the 37 failures of the compiled policy, 18 occurred at actions 160–180. The direct policy completed 17 of those 18 starts. The two training modes ran on separate cards. Training variation and device effects remain possible explanations.

## Additional paired runs

Each row compares separate single-device training runs. Both policies then ran in direct mode on one M890 evaluator. Each policy had 192 matched starts, with 64 starts per evaluation seed. Standing uses the training clip. The other three motions use held-out clips. These starts share the same trained weights. They do not represent 192 independent training runs.

| Motion and training seed | Comparison order | Steady steps/s | Total minutes | Finished out of 192 | Mean anchor error (m) |
| --- | --- | ---: | ---: | ---: | ---: |
| Walk 43 | M890 compiled / M890 direct | 18,177 / 5,792 | 14.29 / 17.90 | 139 / 187 | 1.959 / 1.252 |
| Walk 44 | M890 compiled / M890 direct | 18,011 / 5,574 | 14.45 / 18.61 | 187 / 94 | 0.813 / 1.521 |
| Walk 45 | M890 compiled / M890 direct | 17,902 / 5,505 | 14.36 / 18.80 | 176 / 184 | 0.768 / 1.063 |
| Walk 43 | M890 direct / baseline direct | 5,792 / 5,727 | 17.90 / 19.85 | 187 / 174 | 1.395 / 1.039 |
| Turn 43 | M890 direct / baseline direct | 5,443 / 5,288 | 19.03 / 21.28 | 186 / 190 | 2.910 / 3.152 |
| Jump 44 | M890 direct / baseline direct | 5,879 / 6,465 | 17.63 / 17.71 | 137 / 170 | 0.800 / 1.234 |
| Jump 45 | M890 direct / baseline direct | 5,575 / 5,867 | 18.59 / 19.44 | 154 / 97 | 0.586 / 0.826 |
| Jump 46 | M890 direct / baseline direct | 5,789 / 5,862 | 17.91 / 19.41 | 181 / 146 | 1.605 / 1.491 |
| Stand 43 (seen) | M890 direct / baseline direct | 5,808 / 5,647 | 17.87 / 20.06 | 190 / 145 | 0.566 / 1.621 |

**Walking speed.** For seeds 43 and 44, compilation increased steady throughput by factors of 3.14 and 3.23. The first learning block took 388.55 and 393.75 seconds, compared with 6.51 and 6.64 seconds in direct mode. Total training time including startup fell 20.15% and 22.33%. Steady rates use 6,103,040 environment steps from learning blocks 2–150. The policy learning phase accounted for about 93% of the steady time saved on seed 43.

**Walking quality.** For seeds 42, 43, 44 and 45, the compiled policies completed 20 fewer, 48 fewer, 93 more and 8 fewer starts than the corresponding direct policies. The two training devices switched modes between seeds 43 and 44. The policy with higher completion came from the same device both times. On device 7, an additional direct retraining run for seed 43 finished 148 starts versus 147 for the original compiled policy in the same replay. The two policies disagreed on 63 of the 192 starts. These runs cannot separate training variability, device and compilation effects. Keep compilation opt-in pending same-device controls and repeated training. The [training metrics](walking-training.csv) show why reward alone is insufficient. On seed 43, the last 20 learning blocks averaged 12.090 reward in direct mode and 12.086 with compilation, despite a 25 percentage point completion gap.

![Completion and anchor error across five jump training seeds](jump-seeds.png)

**Jumping.** The completion difference changed direction across seeds with compilation off on both platforms. All failures in the three new jump pairs triggered the 0.25 m vertical anchor error rule, which ignores horizontal drift. For seed 44, the 124 shared completions averaged 1.000 m versus 1.610 m of horizontal error and 0.087 m versus 0.080 m of absolute vertical error. A smaller mean 3D error can coexist with more height failures. For seed 45, 38 of 38 M890 failures and 94 of 95 baseline failures occurred by action 116. For seed 46, M890 completed 35 more starts, yet its mean anchor error was 0.114 m larger. Across the five original seed pairs (42–46), M890 had fewer completions for the first three seeds and more for the other two. The totals were 787 and 780 out of 960 (81.98% and 81.25%). Giving each training seed equal weight, mean anchor errors were 1.094 m and 1.060 m. The per-seed differences in completion ranged from −33 to +57 starts. These counts exclude alternate replays and retraining with the same seed. Similar totals mask large differences within individual seed pairs and do not establish platform equivalence.

The [paired measurements](paired-runs.csv) use two populations. Shared errors cover all pre-action states where both policies were active. Axis errors cover only starts that both policies finished. Flags can coincide. Action 116 is a descriptive boundary taken from the seed-43 jump failures. The final second covers actions 449 through 498.

### Numerical and replay checks

For walking seed 43, the first 580 joint target features matched across direct and compiled execution. The largest difference in the 60 relative orientation components was 3.80e-7. Comparing the same saved FP32 results against a NumPy FP64 quaternion calculation gave mean absolute errors of 5.732e-8 in direct mode and 5.722e-8 with compilation. Both modes had a maximum absolute error of 5.169e-7. A second calculation using the original function on CPU in FP64 agreed with the NumPy reference to within 8.2e-16. This check covers one input batch.

Running goal assembly directly while keeping the other compilation settings restored identical first actions on that batch. In full training on seed 45, that mode produced 17,914 steady steps/s and 171 completions against 5,505 and 184 for direct mode on the same device. A second direct replay of the selective policy in a separate pair finished 165 starts. The replay inputs and weights matched. Of the 192 starts, 24 had different outcomes. The 156 shared completions had a median anchor separation between runs of 0.491 mm after one second and 477.29 mm at 9.94 seconds. This measures repeatability. Both runs used direct inference.

### Fixed-weight repeatability

![Changes in walking completion on identical repeated inputs](walking-repeatability.png)

We ran the same checkpoint twice on one M890 device with compilation disabled for evaluation. Both runs used the same 192 held-out starts, simulation context and initial policy inputs. Each cell counts how many starts changed from success to failure or vice versa. Each device uses the same initial conditions, so counts from different devices are correlated.

| Walking training seed | Device 6 direct | Device 6 compiled | Device 7 direct | Device 7 compiled |
| --- | ---: | ---: | ---: | ---: |
| 43 | 2 | 38 | 1 | 42 |
| 44 | 69 | 2 | 53 | 1 |
| 45 | 3 | 3 | 8 | 2 |

On device 7, the compiled checkpoint for seed 43 finished 140 starts in each replay. Yet 21 starts changed from success to failure and 21 changed in the opposite direction. The direct checkpoint was more sensitive at seed 44. Training mode alone cannot explain replay variability. The [14 recorded pairs](direct-repeats.csv) include a third device for seed 43. Separation is the median 3D distance between anchor trajectories at 1 s and 9.94 s over the starts that completed both times.

In a separate first-action diagnostic, three fresh processes ran the direct walking configuration with seed 43 and 4,096 environments. Inputs, actions, sorted contact geometry, contact positions, contact distances and unconstrained accelerations matched between runs at the first physics substep. Generalized constraint forces differed in 3,141 to 3,146 environments across the three pairs. These differences appeared before any network update. Their downstream effect on completion remains unquantified.

In a separate diagnostic, we ordered the constraint rows, enabled deterministic reductions, and split the two sparse Newton matrix launches into batches of 128 worlds. This avoided a temporary array size limit at 4,096 worlds. Across three ordinary runs the next state differed in 3,305 to 3,315 worlds per pair. Across three diagnostic runs the recorded next states matched in all 4,096 worlds. All six runs had identical initial observations, actions and controls. The [saved-array comparison](path-check.csv) reports the largest component difference per world. State vectors mix units, so these values cannot be interpreted as distances.

The diagnostic measured repeatability during one action. The largest absolute difference between the diagnostic and ordinary next states was 2.48e-4. A stable result may still have physical or tracking error. These experimental changes are excluded from the training recipe. To reproduce the ordinary replay test, pass the same checkpoint directory for both `--candidate` and `--baseline` in the [record command](../../replay/README.md) and compare the `success` arrays by start index.

### Repeating a full walk with fixed weights

![Walking completion with the same weights and starts](walking-paired.png)

We selected the two checkpoints with the most variable repeat outcomes. In the diagnostic evaluator only, we ordered sparse constraints and used deterministic atomics with 64 parallel starts. Direct inference, motion data, weights and the original termination rules stayed fixed. A separate [first-action check](cross-motion.csv) found matching physical fields, rewards and next states across three processes for five more motion and seed combinations.

With the direct checkpoint from seed 44, the number of starts that changed outcome between runs dropped from 69 to 0 out of 192. With the compiled checkpoint from seed 43 it dropped from 42 to 0. The two diagnostic runs completed 97 and 145 starts respectively for those policies, with identical outcomes, stop steps and recorded tracking data through first termination. The [paired counts](replay-summary.csv) include all three evaluation seeds. This comparison measures repeatability for two sensitive checkpoints. It cannot establish an accuracy advantage for either training mode.

The original jobs reached their time limit during the final group of the second replay. For that group a new process repeated the initialization sequence, checked the policy inputs, context and initial state, and ran the entire group again. A separate device reproduced the first-episode data of both checkpoints for evaluation seed 2026. Raw position buffers can differ after a terminated slot resets. The existing scorer stops at first termination.

In the cross-motion CSV each numeric result is the largest count of changed worlds out of 64 across three pairwise comparisons. In the paired summary, all three first-episode groups per diagnostic checkpoint matched. The complete buffers matched in two groups per checkpoint. The remaining differences were confined to positions after reset in the restarted group.

Both paths logged solver or line-search iteration warnings. Fixed-order evaluation was substantially slower. It remains a diagnostic outside the training recipe.

## Walking across evaluators

We replayed the same two seed-43 direct policies on baseline and two M890 hosts. The test used standard constraint ordering, a held-out walking clip and 192 starts per policy and evaluator. The baseline simulator used the stored M890 initial positions and velocities. All 11 reset fields matched across systems. The evaluators computed actions and physics independently. The M890 hosts used the same image with different drivers. Torch versions differed between M890 and baseline.

![Mean forward position and completed starts for each policy on three evaluators](walk-evaluators.png)

[Completion counts](walk-evaluators.csv) include all 192 starts. Position statistics use the 157 starts that finished in all six runs. At 9.94 s we projected the pelvis position onto the line from the reference start to the goal 4.166 m ahead. On the new M890 host, the M890 policy finished more often but reached only 2.144 m versus 3.397 m for baseline. Mean horizontal distance to the goal was 2.327 m and 1.497 m respectively.

### Repeatability of the held-out walk

[Changing M890 hosts](walk-paired-change.csv) shifted the forward means by only 3.29 mm and 3.47 mm for the M890 and baseline policies. Individual starts varied more. On the same 157 starts the median horizontal separation between final pelvis positions was **460 mm and 185 mm**. This measures variation between replays. The distance to the goal measures tracking accuracy.

[Two additional controls](walk-host-controls.csv) repeated the original run on the previous M890 host, first on the same card (A) and then on a different card (B). Across the 152 starts completed by both policies in all four M890 recordings, median endpoint separation for the M890 policy was 470 mm in A, 504 mm in B and 464 mm after migration. Across all 192 starts the initial actions matched, but some constraint forces already differed on the first recorded step. These runs cannot isolate a driver effect or establish platform equivalence.

## Fixed-order policy comparison

We replayed saved policies with fixed sparse constraint ordering and deterministic accumulation. Each pair ran on a single M890 evaluator with direct inference. We checked the weights, motion clip, initial states, simulation context and first policy inputs against the archived runs. The diagnostic changed only replay. Training and the standard launcher retain their original settings.

Keep these results separate from the standard replays above. For example, the same seed-44 jump policies completed 137 and 170 starts in standard replay and 142 and 167 here. Each pair has 192 matched starts. The training seed identifies an independent training run. These comparisons measure learned behavior in a common simulator and cannot establish equivalence between native simulators.

### Direct training on M890 and baseline

Values are **M890 / baseline**. The reference XYZ coordinates matched exactly across all 471,706 samples where both policies were still active. Standing uses the training clip. The other clips were held out.

| Motion | Training seed | Finished / 192 | Both finished | Mean anchor error (m) | Relative body error (mm) | Final XY error (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk | 43 | 188 / 175 | 173 | 1.419 / 0.992 | 141.667 / 147.489 | 2.381 / 1.552 |
| Turn | 43 | 184 / 190 | 182 | 2.903 / 3.157 | 74.695 / 71.258 | 5.380 / 5.751 |
| Jump | 44 | 142 / 167 | 126 | 0.790 / 1.226 | 131.621 / 118.888 | 1.312 / 2.053 |
| Jump | 45 | 151 / 97 | 90 | 0.586 / 0.819 | 130.164 / 138.188 | 1.552 / 3.269 |
| Jump | 46 | 184 / 157 | 152 | 1.593 / 1.506 | 121.169 / 115.123 | 0.692 / 2.178 |
| Stand | 43 | 190 / 146 | 144 | 0.587 / 1.663 | 64.807 / 87.095 | 1.323 / 4.404 |

In both tables, anchor and body errors average over the common active interval, with equal weight per start. Final XY error is the mean horizontal distance from the reference at the last pre-action sample, restricted to the starts both policies finished. This last metric excludes early failures. Always read it with the joint completion count.

### Horizontal tracking

![Mean horizontal distance to the walking target for the 173 starts both policies finished](walk-horizontal.png)

Both walking policies began with identical XY offsets, averaging 0.037 m in magnitude. At 9.94 s, baseline was closer on 137 of 173 starts. The policy trained on M890 finished more starts, yet its final horizontal error averaged 0.829 m higher.

The [walking data](walk-horizontal.csv) contain 498 pre-action samples at 0.02 s intervals. Each row gives the mean Euclidean distance in XY across the same 173 starts, in meters rounded to three decimals. The two `_smaller` columns count starts with strictly lower error for that policy before rounding. Ties count for neither side.

In a separate CPU test we held the walking reference fixed and translated only the robot root. For both frozen seed-43 policies, adding 1 m along X or subtracting 1 m along Y changed **0 of 498** action vectors. Raising the robot by 0.10 m changed **498 of 498**. Each comparison covered all 29 action outputs.

The actor sees height, orientation information, body-frame velocity and joint state. Its goal omits the horizontal offset to the target. The world model receives relative positions, and the training reward includes global root position. The position termination rule checks height. This explains how horizontal drift can coexist with completion. The probe cannot identify why one trained policy drifted farther.

### Compiled and direct training on M890

Values are **compiled / direct** on held-out walking. All 236,759 shared active samples had identical reference XYZ coordinates. The direct policy for seed 43 appears in both tables. Its comparison partner changes the common time window and the set of joint completions, so the reported errors change too.

| Training seed | Finished / 192 | Both finished | Mean anchor error (m) | Relative body error (mm) | Final XY error (m) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 145 / 188 | 144 | 1.992 / 1.290 | 151.071 / 139.578 | 3.913 / 2.390 |
| 44 | 187 / 97 | 95 | 0.823 / 1.512 | 138.043 / 146.722 | 1.461 / 3.486 |
| 45 | 177 / 183 | 172 | 0.759 / 1.025 | 161.815 / 145.138 | 0.825 / 1.751 |

The direction of the completion difference varies by seed. Keep direct training as the default.

## Solver iteration limits

We repeated both checkpoints in four [solver configurations](iteration-limits.csv). Each row uses two fresh processes, the same weights and the same 192 starts. Each process used the standard unordered solver. The control at 10 solver iterations and 20 line-search iterations is a new pair of runs. Its counts can differ from the earlier study.

| Training mode and seed | Original limits | Solver limit doubled | Line-search limit doubled | Both limits doubled |
| --- | ---: | ---: | ---: | ---: |
| Direct 44 | 64 | 65 | 69 | 59 |
| Compiled 43 | 44 | 31 | 44 | 36 |

Each cell counts starts where exactly one repeat completed. Raising both limits to 20 and 40 removed all logged iteration-limit warnings in this trial. Outcomes still changed on 59 and 36 starts. Warning counts include all logger output, which may include automatically reset slots. They do not count failed first episodes. One pair per setting cannot estimate a reliable gain. The default limits remain unchanged.

## Reproduce and interpret

Follow the [training and replay guide](../../replay/README.md) for the standard protocol. The comparison uses direct policy updates with the world-model graph retained. It leaves the default standing entry point unchanged. Only the standing asset ships with this recipe. The other six clips require authorized access and matching SHA256 digests. Run `python plot.py` here with Matplotlib to regenerate the charts from the aggregate CSV files, except for the archived three-evaluator figure above. To regenerate only the horizontal tracking figure, run `python -c "from plot import walk_horizontal; walk_horizontal()"`.

The runs used prepared environments. A runtime check found a stock Warp texture header in the M890 replay environment, so these results do not validate the recipe's texture patch or a fresh build. Training finished without logged nonfinite values. Both systems reported line-search and solver iteration limits. Counts are in [training.csv](training.csv). These results cover the named clips only and establish no application-wide acceptance threshold.
