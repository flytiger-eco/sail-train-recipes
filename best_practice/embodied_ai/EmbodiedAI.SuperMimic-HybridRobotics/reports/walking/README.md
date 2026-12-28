# SuperMimic walking on one device

**Steady training was faster on M890. Tracking quality varied across runs.** Each platform trained its own policies and evaluated them locally on a separate walking clip. We compared each robot with the reference motion. The two training seeds do not establish equivalent motion tracking.

![Pooled training rates and paired endpoint errors by training seed](comparison.png)

## Training throughput and replay completion

| Training BF16 scopes | baseline steps/s | M890 steps/s | M890 change | baseline finishes | M890 finishes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 5,505 | 5,820 | +5.72% | 370/384 | 359/384 |
| On, archived baseline | 5,399 | 5,838 | +8.14% | 372/384 | 362/384 |

The BF16-on comparison uses earlier baseline runs with matching settings and different monitoring instrumentation. We kept two additional seed 46 baseline repeats separate from the main comparisons. [Run-level measurements](runs.csv) include all ten runs. The `series` column distinguishes `main`, `archive` and `repeat`.

**Startup changes the timing conclusion.** With BF16 off, the initial sample and first learning block together averaged 224.5 s on M890 and 8.1 s on baseline. Including them, the logged iteration times averaged 1,273.2 s on M890 and 1,116.7 s on baseline. These sums exclude unlogged overhead and replay. The steady advantage came from lower policy learning time, which outweighed longer collection and world model learning times. Cache state affects startup.

## Accuracy on common starts

Each policy attempted 192 starts per seed. A finish requires reaching the end without a height or orientation failure. This rule permits sideways drift and short travel. No finished trajectory ended behind its starting point along the target direction in these runs.

| BF16 | Seed | Both finished | baseline only | M890 only | Neither | baseline endpoint error | M890 endpoint error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 46 | 173 | 11 | 7 | 1 | 0.710 m | 0.983 m |
| Off | 47 | 177 | 9 | 2 | 4 | 0.614 m | 1.712 m |
| On, archived baseline | 46 | 171 | 13 | 7 | 1 | 2.001 m | 1.094 m |
| On, archived baseline | 47 | 180 | 8 | 4 | 0 | 1.797 m | 0.566 m |

[Paired errors](paired.csv) include only starts completed by both policies in that row. Endpoint error is the mean horizontal distance from the robot anchor to the target at 9.94 s. The target travels 4.166 m. Path error averages horizontal distance over all 498 recorded frames. The `xy_m` and `path_xy_m` columns in [runs.csv](runs.csv) use each policy's own finishers, so their denominators can differ.

For example, both baseline training runs with seed 46 and BF16 off finished 184/192 starts each. Mean endpoint error over each run's finishers changed from 0.709 m to 1.177 m. A fixed training seed still allows variability. Each set of 192 starts evaluates one policy, so it cannot substitute for independent training runs.

## Protocol

- **Runtime.** These tests used separately prepared PyTorch packages `2.13.0+v0.1.0.ppu2.2.0` on M890 and `2.13.0+cu130` on baseline. Both reported Warp 1.17.0 and MuJoCo 4.0.1. The [standing recipe](../../README.md) builds against PyTorch 2.10.0. Its packaged image has no matching walking measurement here.
- **Training.** Use the `seen/walk.npz` clip identified by [the launcher](../../replay/run.py), training seeds 46 and 47, 4,096 environments, 1,501 sampling iterations, log interval 10 and save interval 1,500. Match initial actor, critic and dynamics parameter digests per seed. Use one device per run, direct policy updates and disabled Torch compilation. Both M890 settings for a given seed used the same card, with the order reversed between seeds.
- **Precision.** After device setup, the diagnostic set `torch.backends.cuda.matmul.fp32_precision = "ieee"` for training and evaluation. BF16 on preserved the two upstream autocast scopes in the dynamics network and the actor during imagined rollouts. BF16 off disabled both scopes together on both platforms. The FP32 matrix setting by itself leaves these scopes enabled.
- **Timing.** Divide 6,103,040 transitions per run by the sum of logged `Iteration time` values in blocks 2 through 150. This excludes the first sample, first learning block, unlogged work and evaluation. Pool by dividing total transitions by total time across seeds. Phase timers round independently.
- **Evaluation.** Strictly reload the final actor, critic and world model on each training platform. Use `held/walk.npz`, start sampling and three batches of 64 starts with reset seeds 42, 1337 and 2026. Restore the same primitive reset states before simulator forward and verify the randomized physics inputs and reference positions. Measure the first episode through 498 actions at 50 Hz. Preserve the original solver and termination settings. Solver and line-search iteration warnings occurred.

The [optional launcher](../../replay/README.md) provides the clip checks, direct training path and ordinary paired replay. The study added process-local precision controls, saved reset inputs and training diagnostics. These extra controls and private inputs are outside the launcher. Running its defaults alone will produce a different protocol.

## Check the published results offline

Run from this directory. The first command uses only Python's standard library and verifies paired counts against individual totals. The second needs Matplotlib and writes a new PNG without overwriting the bundled image.

```bash
python3 -B plot.py
python3 -B plot.py --output comparison-local.png
```
