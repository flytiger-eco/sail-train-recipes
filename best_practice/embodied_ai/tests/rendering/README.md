# Gaussian RGB-D regression checks

Compare software ray tracing changes and measure differences from a native RGB-D capture. The tests run on CPU with Python 3.10+ and NumPy. The optional LDR FLIP score requires the Python module `flip_evaluator`. Run these commands from the repository root.

```bash
suite=best_practice/embodied_ai/tests/rendering
python3 -B -m unittest discover -s "$suite" -p 'test_*.py'
python3 -B "$suite/check_render.py" regression control.npz optimized.npz
python3 -B "$suite/check_render.py" measure native.npz optimized.npz --flip
```

## Frames

Use aligned, trusted NumPy archives without pickle. Match scene, lens, pose, output variables, frame index, sampling phase, image orientation and color processing before comparing. Record renderer versions, seeds and warm-up separately. Keep all original pixels. Compare every required phase and view independently.

| Array | Shape and units |
| --- | --- |
| `rgb` | H × W × 3 uint8 LDR. Minimum height and width are 7. |
| `z` | H × W floating-point axial depth in meters, positive for hits |
| `xyz` | H × W × 3 floating-point camera-space positions in meters. Use three NaNs for a miss. |
| `alpha` | H × W floating-point opacity from zero to one, required in regression mode |
| `risk` | H × W boolean flags, required in regression mode |

For the Gaussian example, supply the exported frame in this normalized representation. Convert source distance units explicitly and preserve the original validity mask. A radial distance image cannot substitute for axial depth.

## Interpreting results

- **Regression** checks a software change against the existing software renderer. The default requires identical RGB. A predeclared `--rgb-limit 1` permits one integer level per channel. Depth, XYZ, opacity and risk must match in dtype and value, with NaNs at the same locations. A mismatch exits with status 1.
- **Measure** reports quantitative differences from the reference capture without imposing any acceptance threshold. A zero exit means measurement completed. SSIM uses valid 7 × 7 windows over RGB with sample covariance. Optional FLIP uses 67 pixels per degree. Use lower FLIP and higher SSIM for a closer match. An RGB-only reference requires a separate evaluation.
- Geometry error uses points valid on both sides. Inspect the number of unmatched validity flags, paired count, 95th percentiles and counts above 10 mm and 1 m. A single wrong object can be invisible to a percentile. For each error above 1 m, the checker also tests whether either frame has a four-connected neighbor with a miss or an axial depth jump above 1 m. These points remain in all statistics. Proximity to a boundary is a diagnostic, never an exemption.
- The synthetic controls demonstrate that a perfect RGB score and zero XYZ P95 can coexist with a two-meter error. An archive cannot prove equal camera setup, correct rendering on other assets or task success.
