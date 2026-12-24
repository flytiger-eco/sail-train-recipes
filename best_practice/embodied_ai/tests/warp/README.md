# Warp texture and geometry checks

Run the commands from this directory. The offline suite needs Python 3.10 or newer and the standard library. It checks hand-counted texel IDs and injects incorrect truncation, wrapping, nonfinite data and missing outputs. It does not run a Warp kernel.

```bash
python3 -B -m unittest discover -s . -p 'test_*.py'
```

## Test the installed runtime

Use the recipe environment with NumPy, Warp 1.17.0 and its native headers. For the CPU backend, use a CPU-only environment. For an accelerator, expose exactly one assigned device in an isolated container. The accelerator command uses its local index. Each invocation uses a fresh kernel cache and prints the header digest. Record the exit code and both output streams.

```bash
python3 -B check_texture.py --device cpu
python3 -B check_texture.py --device cuda:0
```

Use the following command in place of the accelerator command to include 20 installed Warp tests covering rounding, arithmetic, 2D textures, BVH queries and refit, and mesh ray intersections. This requires the Warp test modules, their dependencies including USD Python bindings, and unpacked example assets including the bunny mesh. The runner requires unique accelerator-specific method names. Missing cases, skips, expected failures and execution errors fail the run.

```bash
python3 -B check_texture.py --device cuda:0 --upstream
```

## Interpretation

For a normalized coordinate with WRAP, the nearest index is `floor(coord * size) % size`. At width four, a coordinate of -0.125 must select column three and -1, 0 and 1 must select column zero. Truncating negative fractions or clamping before wrapping can select a different texel. Scalar rounding alone does not exercise texture addressing.

The extra check samples 35 UV pairs on one-, two- and four-channel float textures. U and V each take a turn wrapping while the other axis clamps. Coordinates are exactly representable in FP32. Unique nonzero texel values make a border read observable. All 245 channels must match exactly. The run fails on any mismatch or incomplete result. Run each implementation separately. A CPU result only describes the CPU path.

These tests cover selected inputs and installed functions. They leave other formats, mip levels, arbitrary image content, full-scene rendering and training convergence unverified.

## Device regression example

In a paired Warp 1.17.0 run on M890, the selected 20 upstream tests passed with both header versions. The additional nearest WRAP probe reported 112 mismatches out of 245 channel values with the original header and zero with the corrected header. Each isolated process used a fresh cache. These counts describe one comparison. The checker computes expected values from the texture layout and coordinates on each run. It does not install a fix or require a particular header digest.
