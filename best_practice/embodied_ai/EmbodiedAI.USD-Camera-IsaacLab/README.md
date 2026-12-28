# D · IsaacLab USD Camera on M890

Two 640 × 480 cameras observe eight rigid objects falling onto a checkerboard for 100 steps at 60 Hz. The [IsaacLab v3.0.0 tutorial](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/scripts/tutorials/04_sensors/run_usd_camera.py) uses PhysX and RTX on baseline. The default M890 launcher keeps **accelerator PhysX** and replaces the unavailable RTX camera with Newton's Warp software sensor. This is a headless sensor example with no policy training.

**Scope.** The live adapter ran in a prepared Kit environment. The portable launcher still needs a device rerun on a fresh host. Three archived captures pass the offline checks below. Motion after contact and RGB shading can differ substantially from baseline.

[Run with PhysX](#run-with-physx) · [Measured results](#live-physx-results) · [Offline rendering study](#offline-rendering-study) · [Optional MJWarp variant](#optional-mjwarp-variant)

## Run with PhysX

Use an allocated M890 on a Linux Docker host with `ppu-smi` and a **trusted, prepared** camera image and named Docker volume. The image and volume are external prerequisites. The G1 workspace alone cannot supply the PhysX plugins.

| Component | Tested configuration |
| --- | --- |
| Image | CPython 3.12, PPU SDK, device-compatible PyTorch, Newton 1.6.1 and PPU Warp 1.17.0 |
| Runtime volume mounted at `/stage` | IsaacLab v3.0.0 checkout under `build/dst/IsaacLab`, Warp source under `build/ppu_work/warp117_src`, the Kit caches and the PPU PhysX 110.3.2 extensions |
| Kit bootstrap | One `build/ppu_work/physx_amp_*/customer/env.sh` defining `KIT`, `HOSTLIB`, `EXT` and `DEP` with container paths. The parent PhysX directory must include the [pinned bootstrap](../../../dockers/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim/build_drivers/probe_kit_gpu.py). The volume also needs [the launcher helpers](../../../dockers/embodied_ai/EmbodiedAI.Humanoid-AMP-isaac-sim/run_customer_scene_b.py) in `src/`. |
| Assets | The Isaac 6.2 checkerboard USD and both textures. Run `bash assets.sh` once or set `USD_ASSETS` to an absolute directory containing `Isaac/IsaacLab/Environments/Grid/`. |

Use the example only after accepting the applicable NVIDIA Kit license. Set `OMNI_KIT_ACCEPT_EULA=yes` in your shell if you have accepted it. The launcher checks that variable, inspects the requested card and checks its UUID inside a single-device container. It runs offline with read-only code, assets and runtime. The output directory defaults to the recipe directory. Set `OUTPUT_ROOT` to an existing writable directory to change it.

```bash
cd best_practice/embodied_ai/EmbodiedAI.USD-Camera-IsaacLab
bash assets.sh
export IMAGE=your-prepared-camera-image
export PHYSX_STAGE=your-prepared-camera-volume
GPU=0 SCENE_SEED=103 bash run.sh
```

Replace the example image, volume and device index with your own. Each run prints a new `camera.*` output directory. The default scene seed is 42. The launcher exits on a failed check and never switches physics backends automatically.

### What runs and what to verify

1. [Kit startup](physx/kit_camera.py) checks the tutorial and bootstrap hashes before using their code. It reuses the Kit setup and shutdown sequence without invoking AMP training. It creates a reproducible tutorial scene from the supplied seed and defers camera creation to the adapter. The installed files remain unchanged.
2. PhysX simulates the original colliders. Each step, [the sensor](physx/physx_sensor.py) copies eight positions and XYZW rotations into kinematic render shapes, refits the BVH and captures both views with a replayed Warp graph. Newton never advances the dynamics. The [display meshes](physx/primitive.py) and [RGB transform](physx/tonemap.py) affect rendering only. The display uses a fixed light, an approximate ambient and direct balance and a filmic curve. It reads no baseline images or poses.
3. The [capture verifier](physx/verify.py) checks the active backend, tensor device, Kit shutdown, motion, timing, calibration, finite positive depth and label consistency. Recheck an exported directory with Python and NumPy using `python3 physx/verify.py /path/to/camera.run`. Verify file integrity from that directory with `sha256sum -c SHA256SUMS`.

The four `f{step}.npz` archives at steps 5, 20, 50 and 100 store both cameras, intrinsics `K`, camera and object poses, raw shape indices and integer labels. Each matching `info{step}.json` maps segmentation colors to classes or USD prim paths.

| Output key | Per-camera array | Meaning |
| --- | --- | --- |
| `rgb` | 480 × 640 × 3 uint8 | Software display color |
| `distance_to_image_plane` | 480 × 640 × 1 float32 | Axial depth in metres |
| `normals` | 480 × 640 × 3 float32 | Surface normal |
| `semantic_segmentation` | 480 × 640 × 4 uint8 | Class color |
| `instance_segmentation` | 480 × 640 × 4 uint8 | Object color |
| `instance_id_segmentation_fast` | 480 × 640 × 4 uint8 | Visual primitive color |

The [mask mapping](physx/channels.py) assumes one visual primitive per object plus the floor. General mesh collections, native RTX IDs, GUI display and point-cloud visualization are outside the adapter. `poses.npy` stores the 100 × 8 × 7 trajectory and `timings.json` contains synchronized times per step. `child.json` records the runtime and exit checks. A passing capture does not establish agreement with the native renderer or the physical world.

## Live PhysX results

[Measurements](reports/live.csv) cover three selected layouts. Each platform ran its own PhysX trajectory on one device. The recorded mean step time includes simulation, pose transfer, both cameras and labeling over steps 11–100. Snapshot copies and file writes fall outside the timer. The paths have different rendering quality, so these timings cannot isolate renderer speed.

| Seed | baseline ms/step | M890 ms/step | Peak center gap (mm) | Visible XYZ P95 (mm) | Mesh mIoU | Object SSIM | FLIP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 103 | 21.54 | 3.22 | 202.280 | 279.966 | 0.79784 | 0.75281 | 0.11241 |
| 201 | 25.36 | 2.82 | 100.556 | 11.457 | 0.95162 | 0.82777 | 0.09750 |
| 208 | 22.92 | 2.77 | 0.263 | 0.084 | 0.99995 | 0.86910 | 0.08848 |

The peak spans eight centers over all 100 steps. Each visual metric averages eight views per layout. XYZ compares camera-space points at the same baseline foreground pixels after back-projecting axial depth. The reported value averages the eight per-view 95th percentiles. It includes visibility and motion differences. SSIM uses valid 7 × 7 windows centered on the baseline objects. FLIP uses the full LDR image at 67 pixels per degree. Seed 208 illustrates how nearly identical geometry can coexist with a color difference. Seed 103 shows how contact outcomes can also change which surfaces the cameras observe.

## Offline rendering study

A **separate offline Cycles replay** used 16 samples and one indirect segment over 17 layouts, four recorded steps and two cameras. This experiment used the same renderer and settings once with baseline transforms and once with independent M890 transforms. Both comparisons used the original moving RTX images. [Per-view foreground scores](reports/cycles-foreground.csv) pair `matched_ssim` and `own_ssim` by layout, step and camera. The 0.95 cutoff is a diagnostic threshold.

| Replay transforms | Mean foreground SSIM | Views at or above 0.95 |
| --- | ---: | ---: |
| Baseline transforms | 0.95437 | 93/136 |
| Independent M890 transforms | 0.93641 | 69/136 |

The independent replay took 349.24 ms per image after excluding each process's first image. This includes CPU denoising and EXR output. The live adapter does not run Cycles. These scores describe offline images only.

## Optional MJWarp variant

The older [launcher](run_mjwarp.sh) and its performance studies below use a different physics engine. Choose this variant explicitly only when reproducing the MJWarp experiments. The PhysX launcher ignores `CAMERA_BLOCK_DIM`.

Reuse the prepared G1 IsaacLab workspace, matching image, and CPython 3.12 usd-core 26.11 directory. Set ISAAC_WORKROOT, IMAGE and USD_DEPS. Run bash assets.sh once to prepare the ground USD and textures, then bash run_mjwarp.sh. The launcher checks the requested idle device, verifies its UUID inside an offline container and writes a unique test directory.

The official object-generation loop is pinned by SHA256. The adapter uses InteractiveScene with MJWarp and two Newton Warp sensors. Each cone uses a 48-sided convex mesh. The five saved snapshots contain RGB, depth, normals, integer semantic and instance segmentation, and derived object IDs. The latter assume one visible mesh per object. This workflow does not implement general RTX mesh-instance IDs, GUI display or point-cloud visualization. Camera output and motion differ from PhysX and RTX. The adapter was tested with site-specific paths. This parameterized launcher requires a prepared environment.

### Run the MJWarp variant

Set the following environment variables to the prepared [G1 workspace](../EmbodiedAI.Isaac-Velocity-Rough-G1/README.md), its Docker image and the directory containing the USD Python modules. Use absolute host paths. Run the example from the repository root on a host with an available card.

```bash
export GPU=0
export ISAAC_WORKROOT=/absolute/path/to/g1_workspace
export IMAGE=embodiedai-isaac-velocity-rough-g1:M890
export USD_DEPS=/absolute/path/to/usd_python
cd best_practice/embodied_ai/EmbodiedAI.USD-Camera-IsaacLab
bash assets.sh
bash run_mjwarp.sh
```

The launcher prints the output directory and device index. The trial saves frames from two cameras at 640 by 480 pixels. The prepared-host validation covered 100 simulation steps. Inspect the frame arrays, labels and mapping before using derived object IDs. The independent simulation and reference renderer can disagree on body poses and object visibility.

### MJWarp single-card comparison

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

To test on a prepared host, run these commands from the recipe directory. Use the same allocated card for both trials. The default remains 64. The other supported values are 256 and 384.

```bash
unset CAMERA_BLOCK_DIM
bash run_mjwarp.sh
CAMERA_BLOCK_DIM=256 bash run_mjwarp.sh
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

The MJWarp launcher keeps the original MJWarp physics settings. Smaller buffers could truncate contacts in another scene. The kernel trials lack repeatability and matched-state numerical checks.

[Paired data and timing definitions](../performance/README.md)
