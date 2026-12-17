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

The right panel measures a different workload. It includes physics, camera update, output processing and synchronization at steps 11–100. The baseline used PhysX and RTX. M890 used MJWarp and Newton. The poses diverged. Mean SSIM was 0.8481 and the mean of the per-view 95th-percentile XYZ errors on reference objects was 621 mm. The lower live time cannot establish equivalent sensor performance. The live launcher remains unchanged. Its Newton renderer already requests graph capture when supported.

A separate M890 check ran 100 live steps per trial. With four OpenMP and OpenBLAS threads, the mean over three trials was 6.550 ms. One thread averaged 6.554 ms. A temporary change to the label lookup averaged 6.514 ms, a 0.55% reduction smaller than the spread among standard runs. The saved labels matched the mapping in all five snapshots per run. Independent rollouts changed body poses even in repeated standard runs. Neither change is enabled.

[Paired data and timing definitions](../performance/README.md)
