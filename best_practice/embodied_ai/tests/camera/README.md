# Camera geometry checks

Use this CPU-only check to test whether recorded axial depth and segmentation
agree with the first visible surface of a known opaque scene. Each frame uses
its own object poses. No image from a reference device enters the calculation.

## Run the controls

Use Python 3.10+ and NumPy 1.22+ from this directory. No simulator is required.

```bash
python -B -m unittest discover -s . -p 'test_*.py'
python -B -c 'from test_camera_geometry import example, np; np.savez("demo.npz", **example())'
python -B camera_geometry.py demo.npz
```

The example has a hand-computed five-by-five cube silhouette in a nine-by-nine
image. A correct result has 25 foreground pixels, nine interior pixels and zero
errors. Controls cover occlusion, cone and cylinder intersections, range used
in place of axial depth, pose and calibration changes, corrupted masks, invalid
quaternions, malformed depth and unknown colors. A passing control suite checks
the scorer. Run it on actual captures separately.

## Score a portable frame

Use one NumPy NPZ per view. Pass multiple files to obtain one JSON line per view.
Save numeric arrays without pickle. Use trusted local files.

| Array | Shape and convention |
| --- | --- |
| `depth` | H by W, positive finite floating-point axial depth in meters |
| `instance` | H by W integers. Ground is 0. The first object is 1. |
| `semantic` | H by W integers. Ground is 0. Objects use their kind code. |
| `mesh` | Optional H by W integers. Map mesh labels to parent object IDs. |
| `K` | 3 by 3 pinhole camera matrix with zero skew and pixel centers at half-integers |
| `eye` | Camera world position as a vector of three meters-based coordinates |
| `basis` | 3 by 3 rotation with world-space right, down and forward axes as columns |
| `poses` | N by 7 object centers in meters followed by unit XYZW quaternions, local to world |
| `kinds` | N integer codes. Cube 1, cone 2, cylinder 3. |

The geometry matches a specific display configuration. All solids are 0.25 m
tall, centered along local Z. Cubes have 0.25 m sides. Cone and cylinder radii
are 0.10 m and 0.25 m. Both have ten sides with a base vertex at positive X.
The cone tip faces positive Z. Every ray must meet the ground at world Z = 0,
all object bounds must be in front of the camera and some foreground must be
visible. Adapt the geometry to the declared source assets before testing other
shapes. A different tessellation can change visible depth substantially.

## Score original packed tutorial captures

```bash
python -B camera_geometry.py --tutorial-seed 42 capture/f5.npz capture/f20.npz
```

This adapter targets paired 640 by 480 center-ray captures with the tutorial
camera poses and intrinsics. Each `fN.npz` requires its adjacent `infoN.json`
and `poses.npy` trajectory. The adapter compares frame poses with row N minus
one and reconstructs eight object types from the supplied scene seed. It reads
`K`, `poses`, `distance_to_image_plane`, and either `cam` plus `rot` (optical
axes) or `cameras` (graphics axes). Both use XYZW. All three segmentation
channels must be packed RGBA with per-channel `idToLabels` metadata. They are
`semantic_segmentation`, `instance_segmentation` and
`instance_id_segmentation_fast`. Integer-only captures require conversion to
the portable format and the same declared display geometry.

## Interpret results

The scorer clips a center ray against convex half-spaces and selects the
nearest positive intersection, including the ground. It checks every pixel.
A mismatch in any decoded label or a depth gap greater than
`--tolerance-mm` (default 1) fails the view. This default is diagnostic.
Choose application limits independently before comparing devices.

- Exit 0 means all supplied views passed. Exit 1 indicates a discrepancy.
  Exit 2 indicates invalid input or arguments.
- `bad_pixels` counts a pixel once across channels. `errors` counts each channel
  separately. `bad_interior_pixels` counts only expected foreground whose
  three-by-three neighborhood shares its object ID. Boundaries remain in the
  full score. `interior_max_mm` is null if no such interior exists.
- In a local replay of four layouts at four steps with two cameras, the strict
  check detected two exceptional pixels on baseline and four on M890 out of
  9,830,400 per device. No foreground interior discrepancies occurred. These
  historical observations are descriptive. No captured data ships here.

This check cannot validate simulation dynamics, hidden surfaces, transparency,
lighting, sensor noise, or downstream task accuracy. It assumes synchronized
poses, correct calibration and opaque surface sampling. Silhouette ties can
produce large depth differences when adjacent objects are far apart.
