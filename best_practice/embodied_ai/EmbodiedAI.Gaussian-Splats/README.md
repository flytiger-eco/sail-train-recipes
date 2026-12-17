# Gaussian Splats on M890

This experimental recipe renders the fixed 768 × 512 front view from the [OVRTX Gaussian Splats example](https://github.com/NVIDIA-Omniverse/ovrtx/tree/main/examples/python/gaussian-splats). It has two software paths. The separate native RTPT capture script provides a comparison baseline.

| Path | Renderer | Output |
|---|---|---|
| Quality | Cycles CUDA for the mesh background and secondary rays, CPU OpenImageDenoise, then camera-depth-ordered Gaussian compositing with Newton and Warp | A single RGB frame |
| Performance | Warp and Newton with tiled primary rays, ground shadows, reflections and selectable Gaussian bounding volume hierarchies (BVHs) | RGB, axial depth in metres, camera-space XYZ in metres, opacity, a diagnostic risk mask and host timings |

The performance path assumes the example's camera, scene transforms, named meshes, materials, single SH3 field and static geometry. It approximates the lighting and uses at most 48 Gaussian hits for relevant queries. It does not implement the full OVRTX API, all rendering modes, general refraction, arbitrary USD materials or animated scenes.

## Prepare a Linux host

Use Docker, the M890 driver with `ppu-smi`, and host Python with NumPy. The launcher creates one network-disabled container per selected card with read-only inputs and a fresh output directory. The checks and Cycles build use no accelerator. Use paths that the local Docker daemon can mount.

The tested runtime used Ubuntu 24.04, SAIL SDK 2.2.0, CUDA 13, CPython 3.12, Warp 1.17.0 rebuilt for M890, Newton 1.6.1, newton-usd-schemas 0.5.0 and NumPy 2.5.5. Supply a compatible SDK image and a prepared virtual environment that can run at `/venv`. The [G1 workflow](../EmbodiedAI.Isaac-Velocity-Rough-G1/README.md) illustrates the Warp build. Ensure the rebuilt libraries are available to the imported Warp package. A stock wheel alone is insufficient. This recipe does not build the entire Python or driver stack from scratch.

| Host setting | Required input |
|---|---|
| `IMAGE` | Local SDK image with the matching Python interpreter and PPU runtime |
| `WARP_VENV` | Python environment containing Newton and the PPU build of Warp |
| `USD_DEPS` | Python package directory containing usd-core 26.11, Pillow 13.0.0 and OpenEXR 3.5.5 |
| `ASSET_ROOT` | OVRTX asset tree with the five inputs in [assets.sha256](assets.sha256) and the scene layer |
| `OUTPUT_ROOT` | Writable directory outside the recipe, with room for the frames and caches |

Acquire the example and its assets under their upstream terms. Place the downloaded `cactus-100.usdc` next to `gaussian_splats.usda` in `examples/python/gaussian-splats/`. A prepared `gaussian_splats_local.usda` in the same directory takes precedence. Keep the four supporting files under `tests/docs/data/`. The launcher checks each asset digest and rewrites the cactus reference only in a temporary copy. Preserve the directory layout when relocating the inputs.

Run from this recipe directory. Replace the paths with the new host's locations.

```bash
export IMAGE=pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.0-2.10.0-ubuntu24.04-cuda13.0-py312-20261001
export ASSET_ROOT=/data/ovrtx
export WARP_VENV=/data/warp-ppu
export USD_DEPS=/data/usd-deps
export OUTPUT_ROOT=/data/gaussian-results
python3 -B verify.py
python3 -B launch.py check
```

The offline tests cover device selection, archived timing arithmetic and a synthetic one-worker and two-worker shared-memory comparison. The container check imports the kernels, validates the expected USD objects and loads 139,410 splats. It stops before device execution.

## Run the performance path

Select physical card IDs explicitly. Use only idle cards allocated to this run. The launcher rejects duplicate IDs, cards with nonzero utilization and cards using more than 32 MiB. It starts one worker per card, interleaves image rows and waits for the completed shared buffers. A multi-card invocation first measures one card, then the requested group.

```bash
GPUS=0 FRAMES=16 python3 -B launch.py performance
GPUS=0,1 FRAMES=100 MODES=0,1,3,5,6 python3 -B launch.py performance
```

Keep variant 0 first. The default pair is 0 and 3. Variant 0 uses Newton's original BVH. Variant 1 refits a linear BVH with tighter bounds. Variant 3 uses a surface-area heuristic for both reflections and shadows. Variants 5 and 6 swap the two trees between those passes. These numbers identify internal BVH experiments, independent of OVRTX modes.

Under the printed run directory, `n1/frame3.npz` contains the first validation frame and `n1/times3.json` contains per-frame timings. Each group also has card logs and checks over eight sampling phases against the single-card variant 0. Invalid XYZ points are NaN and missing software depth is zero. Negative camera Z points forward. The risk mask flags selected large separations between mesh and Gaussian depth. It is diagnostic and does not filter the reported metrics.

## Run the quality path

Use Blender 5.3.1 Linux x64 with the bundled Cycles CUDA source. The tested archive SHA256 is `32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe`. If the SDK image lacks the required Ubuntu GL and X11 libraries, set `GL_LIBS` to a directory containing those libraries. The build uses a temporary header to avoid duplicate SDK bit casts. It compiles for sm_89 and binds the result only inside the quality container at the kernel location selected by this Blender build.

```bash
export BLENDER_ROOT=/data/blender-5.3.1-linux-x64
export GL_LIBS=/data/gl-libs
python3 -B launch.py build
```

Set `CYCLES_KERNEL` to the exact file printed above or to a compatible previously built kernel.

```bash
export CYCLES_KERNEL=/data/build/card0/ppu.cubin.zst
GPUS=0 SAMPLES=512 python3 -B launch.py quality
```

The run writes `card0/secondary.png`, `card0/hybrid.png` and a log. Compare the final hybrid image against a matching RGB-only reference. This path renders a still image and does not produce the performance path's depth outputs.

## Capture and compare

On a baseline host, run [capture.py](capture.py) with the OVRTX example's own Python environment. Supply a resolved local scene with working asset references. Choose a fresh output directory. It captures RTPT color, distance to the image plane and camera-space positions after one warm-up frame.

```bash
SCENE=/data/ovrtx/examples/python/gaussian-splats/gaussian_splats_local.usda \
CAPTURE_DIR=/data/reference-rgbd FRAMES=8 python capture.py
```

For comparison, use Python 3.12 with NumPy, Pillow and `flip-evaluator==1.7`. Match the camera, output channels, resolution and sampling phase. For RGB-only results use an RGB-only native PNG. Requesting extra render variables changed the native RGB in the archived runs.

```bash
python compare.py /data/reference-rgbd/f1.npz /data/performance/n1/frame3.npz
python compare.py /data/reference-rgb.png /data/quality/card0/hybrid.png
```

## Single-card comparison

![Software frame rates and quality phase durations](../performance/splats.png)

**Native RTPT and software.** At 768 × 512, the native baseline delivered 66.47 FPS and M890 software variant 1 delivered 19.84 FPS (29.8%). The first row uses 100 timed frames on each side. Native capture skips one startup frame, then times rendering and host readback of RGB, depth and camera-space position. The software path also produces alpha and risk. Both exclude saving frames.

Against the first native RGB-D frame, the first M890 variant 1 frame scored SSIM 0.8976 and mean FLIP 0.2120. Depth validity differed at 131 pixels. The 95th-percentile XYZ error was 1.69 mm across 210,065 valid pairs, with 2,152 pairs above 10 mm and 114 above 1 m. The renderers use different sampling and lighting. Treat the ratio as a comparison of complete implementations with different output quality.

**Same software.** With `GPUS=0 FRAMES=100 MODES=0,1,3,5,6 python3 -B launch.py performance`, compare variant 1 with variant 0 first. On M890 the rate rose from **15.66 to 19.84 FPS**. The baseline went from 18.15 to 22.88 FPS. The paired tests used Newton 1.6.1 and Warp 1.17.0 on both systems. The host alternated variant order, warmed each variant three times and timed completed shared-buffer output. FPS is the reciprocal of mean frame time.

On each device, variant 1 matched its own variant 0 across eight sampling phases for RGB, depth, XYZ, alpha and risk. For the first saved variant 1 frame across systems, SSIM was 0.999999, mean FLIP was 0.0000054, validity mismatches were zero and the XYZ error at the 95th percentile was 0.00099 mm over 210,105 valid pairs. Variant 3 changed 1,504 M890 RGB channel values by one level across eight phases. The default selection is unchanged.

The right panel sums the Cycles CUDA bridge at 512 samples and the Warp primary pass for each archived view. These timings include CPU denoising and PNG output. They exclude container startup and full asset import. Software-to-software SSIM ranged from 0.99914 to 0.99974. Against native RTPT, quality-path SSIM ranged from 0.9371 to 0.9595, with the lowest score on glass. These [five views](reports/quality.csv) do not establish performance-path quality on arbitrary scenes. The archived native figure below comes from an independent 800-frame run.

[Paired data and timing definitions](../performance/README.md)

## Archived validation and limits

| Experiment | Observed result |
|---|---|
| Quality, front view, 512 samples per pixel | SSIM 0.9563 and mean FLIP 0.1529 against RGB-only RTPT |
| Quality, five archived views | Four views reached SSIM 0.95. The glass view scored 0.9371. The front metal region scored 0.8454. |
| Performance, variant 3, single card | 21.61 FPS, mean 46.28 ms |
| Performance, variant 3, two cards | 33.92 FPS, mean 29.48 ms |
| Native RTPT, separate 800-frame run | 71.85 FPS |
| Performance, variant 3, first validation frame | SSIM 0.9118 against RGB-only RTPT and 0.8976 against RGB-D RTPT |

See the [quality measurements](reports/quality.csv), [timing samples summarized by variant](reports/performance.csv) and [first-frame comparison](reports/frame-comparison.json). Timings cover 100 warm frames per BVH variant, including dispatch, synchronization and shared-buffer assembly. They exclude initialization, tree construction and file export. The native run used a different renderer and sampling budget. The archived eight-card independent-frame throughput experiment used another implementation and is excluded from these latency results.

SSIM uses valid 7 × 7 RGB windows. FLIP uses LDR sRGB at 67 pixels per degree. Of 210,065 jointly valid XYZ pairs, the 95th percentile error was 1.69 mm and 114 points differed by over one metre. Another 131 pixels differed in validity. Renderer agreement alone cannot certify physical accuracy or successful grasping.

The archived runs preceded packaging. The portable launcher has passed offline tests and scene loading in isolated containers. A complete device rerun on the relocated stack remains pending.

A separate offline Cycles rebuild produced the same 79 executable sections as the archived kernel. The build identifier and command metadata differed. This checks code generation only.
