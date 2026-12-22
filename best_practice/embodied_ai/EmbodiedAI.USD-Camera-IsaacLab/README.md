# IsaacLab USD Camera on M890

Experimental headless adapter for the IsaacLab 3.0.0 camera tutorial. Reuse the prepared G1 IsaacLab workspace, matching image, and CPython 3.12 usd-core 26.11 directory. Set ISAAC_WORKROOT, IMAGE and USD_DEPS. Run bash assets.sh once to prepare the ground USD and textures, then bash run.sh. The launcher selects one idle device, verifies its UUID inside an offline container and writes a unique test directory.

The official object-generation loop is pinned by SHA256. The adapter uses InteractiveScene with MJWarp and two Newton Warp sensors. Each cone uses a 48-sided convex mesh. The five saved snapshots contain RGB, depth, normals, integer semantic and instance segmentation, and derived object IDs. The latter assume one visible mesh per object. This workflow does not implement general RTX mesh-instance IDs, GUI display or point-cloud visualization. Camera output and motion differ from PhysX and RTX. The adapter was tested with site-specific paths. This parameterized launcher requires a prepared environment.

## Run on a prepared host

Set the following environment variables to the prepared [G1 workspace](../EmbodiedAI.Isaac-Velocity-Rough-G1/README.md), its Docker image and the directory containing the USD Python modules. Use absolute host paths. Run the example from the repository root on a host with an available card.

```bash
export ISAAC_WORKROOT=/absolute/path/to/g1_workspace
export IMAGE=embodiedai-isaac-velocity-rough-g1:M890
export USD_DEPS=/absolute/path/to/usd_python
cd best_practice/embodied_ai/EmbodiedAI.USD-Camera-IsaacLab
bash assets.sh
bash run.sh
```

The launcher prints the output directory and device index. The trial saves frames from two cameras at 640 by 480 pixels. The prepared-host validation covered 100 simulation steps. Inspect the frame arrays, labels and mapping before using derived object IDs. The independent simulation and reference renderer can disagree on body poses and object visibility.

## Single-card comparison

![Sensor replay and live dual-camera latency](../performance/camera.png)

The left panel measures two 640 × 480 pinhole cameras in Newton 1.6.1 and Warp 1.17.0. Replay uses recorded rigid poses at steps 5, 20, 50 and 100, with shadows and identical sensor outputs. Each pose had four warmups and 110 alternating pairs of direct and captured updates. Drop the first ten pairs and synchronize every update. M890 latency fell from **1.170 to 1.113 ms** and baseline latency fell from 0.110 to 0.052 ms. Graph capture and file writes are outside the timer.

The experiment captured only the sensor call after warmup. Keep input and output buffers alive, update their contents in place and recapture on layout or topology changes.

```python
with wp.ScopedCapture(device="cuda:0") as capture:
    sensor.update(state, tf, rays, **out)
wp.capture_launch(capture.graph)
wp.synchronize()
```

On both devices, direct and captured color, normals, depth and shape indices matched byte for byte at all four poses. The check also cleared the output buffers and swapped the two camera transforms to catch stale frames. Across systems, eight views had a minimum SSIM of 0.999979 and maximum mean FLIP of 0.000030. Three instance pixels and two semantic pixels differed. Two valid pixel pairs had XYZ error above 100 mm.

The right panel measures a different workload. It includes physics, camera update, output processing and synchronization at steps 11–100. The baseline used PhysX and RTX. M890 used MJWarp and Newton. The poses diverged. Mean SSIM was 0.8481 and the mean of the per-view 95th-percentile XYZ errors on reference objects was 621 mm. The lower live time cannot establish equivalent sensor performance. The default Newton renderer already requests graph capture when supported.

A separate M890 check ran 100 live steps per trial. With four OpenMP and OpenBLAS threads, the mean over three trials was 6.550 ms. One thread averaged 6.554 ms. A temporary change to the label lookup averaged 6.514 ms, a 0.55% reduction smaller than the spread among standard runs. The saved labels matched the mapping in all five snapshots per run. Independent rollouts changed body poses even in repeated standard runs. Neither change is enabled.

### Kernel block size trials

![Block size sweeps on recorded poses](../performance/camera-blocks.png)

In the isolated sensor test, set `kernel_block_dim` on `SensorTiledCamera.update` before capture. Keep the two pinhole cameras, shadows and 640 by 480 resolution fixed. At poses from steps 5, 20, 50 and 100, interleave the four captured sizes in each sweep and reverse the order every four rounds. Discard 12 rounds per pose and time 100 synchronized calls per size. Each bar averages 400 calls. Color, normals, depth and shape indices matched the direct default path byte for byte, including after swapping the cameras and clearing the outputs.

In sweep 2, changing from 64 to 384 threads reduced M890 replay latency from 1.1135 to 0.3581 ms (67.8%). The baseline increased from 0.0529 to 0.0676 ms. This replay uses a simplified scene. The live application launches a separate kernel for each camera with different rays and geometry. In a diagnostic run, the simulation step alone took about 5.24 of 6.7 ms.

| Live M890 series | Default 64 (ms) | Trial (ms) | Change in mean step time |
| --- | ---: | ---: | ---: |
| 256 threads | 6.560 | 6.484 | −1.16% |
| 384 threads | 6.553 | 6.613 | +0.91% |

Each series used three interleaved pairs on one device, averaging steps 11–100 per run. The [live trials](../performance/camera-live.csv) include an excluded series named `overridden`. IsaacLab supplied 64 threads for both settings in that preliminary test. The launcher now passes the option directly to `NewtonWarpRendererCfg`. Tracing the Warp launch confirmed the requested sizes. A separate 256-thread screening run (6.532 ms) had no same-device control and is excluded.

To test on a prepared host, run these commands from the recipe directory. Check that both trials select the same idle card. The default remains 64. The other supported values are 256 and 384.

```bash
unset CAMERA_BLOCK_DIM
bash run.sh
CAMERA_BLOCK_DIM=256 bash run.sh
```

For the quality check, render each live step again at both alternative sizes before advancing physics. Across 100 steps and two cameras per size, RGBA, RGB, planar depth, normals, shape indices, semantic labels, instance labels and derived IDs matched the default byte for byte. Body poses stayed unchanged during these extra renders. Every saved label mapping passed in the timed trials. Independent rollouts still showed pose differences. The small observed gain leaves the option experimental and the RTX comparison above unresolved.

### Live physics and host affinity

These [M890 trials](../performance/camera-physics.csv) keep both cameras at 64 threads, both physics substeps, all eight objects and all outputs. Each timing run uses steps 11–100. Compare configurations within a series. Each configuration has three runs in the first two series.

| Experiment | Setting | Mean full step (ms) | Change vs control |
| --- | --- | ---: | ---: |
| CPU and memory placement | Default | 6.542 | Reference |
| CPU and memory placement | Device-local NUMA node | 6.529 | −0.21% |
| MJWarp constraint rows | 300 (default) | 6.587 | Reference |
| MJWarp constraint rows | 160 | 6.596 | +0.14% |
| MJWarp constraint rows | 128 | 6.572 | −0.22% |

The affinity experiment used Docker CPU and memory sets from `ppu-smi topo -m`. The capacity experiment changed only `sim_cfg.physics.solver_cfg.njmax` before creating the simulation context. Both effects were smaller than the spread among the respective control runs. Every saved frame passed the label mapping check. Independent trajectories differed, including among controls.

**Where time went.** Two additional runs per capacity sampled all 1,200 solver substeps and synchronized after `sim.step()`. The maximum was 104 constraint rows and 28 of 48 contact slots, with no overflow. At the default capacity, physics averaged 5.174 ms of a 6.596 ms instrumented step. With 160 and 128 rows, physics averaged 5.214 and 5.239 ms. Over the 540 timed steps, physics time correlated with the summed solver iterations of both substeps (Pearson r = 0.836). Steps with six iterations averaged 4.621 ms (120 samples). Steps with eight averaged 5.676 ms (119 samples). Preserve the solver tolerance and iteration limit.

**Kernel launch study.** A separate diagnostic changed one MJWarp block dimension at a time. Physics took 5.200 ms at the default 32 threads, 5.119 and 5.135 ms at 64 and 128 threads for blocked Cholesky, and 5.208 ms for each larger line-search block. Each setting had only one run. All 1,000 substeps had clear overflow flags. A preliminary wrapper hid the constructor signature from IsaacLab and reduced the effective limit to 64 rows. Those two trials overflowed and were discarded. The corrected probe preserved the signature, checked the actual 300-row and 48-contact limits, and traced the launched block dimensions.

The launcher keeps the original physics settings. Smaller buffers could truncate contacts in another scene. The kernel trials lack repeatability and matched-state numerical checks.

[Paired data and timing definitions](../performance/README.md)
