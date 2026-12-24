# Humanoid AMP Walk reset checks

Run from this directory with Python 3.10 or newer and NumPy. The commands use CPU only. No simulator, checkpoint, network access or training is needed. The checks read numeric NPZ captures with pickle loading disabled and write JSON to standard output. Exit code 0 means all requested checks passed, 1 indicates a measured mismatch and 2 indicates unusable input.

```bash
python3 -B -m unittest discover -s . -p 'test_*.py'
```

## Quaternion convention

The original Walk motion stores WXYZ. The simulation pose writer and orientation feature computation expect XYZW. The Isaac Lab 3.1.0 AMP motion loader converts the clip during loading. Do not add a second conversion to that path. Check the actual producer contract in other revisions. A unit norm alone cannot detect the wrong component order.

Capture `source_q` and `root_q` as two arrays of shape (N, 4) at the same sampled times and in the same environment order. Use the same body, world frame and interpolation, before any extra rotation or physics step. Capture the simulator readback independently. The verifier relies on this pairing. Use the order at the capture point, without guessing from values.

```bash
# Source contains the original sampled WXYZ orientations.
python3 -B check_reset.py pairs raw-pairs.npz --source-order wxyz

# Source contains the native loader output already in XYZW.
python3 -B check_reset.py pairs loaded-pairs.npz --source-order xyzw
```

The checker reorders only its comparison copy. It rejects nonfinite inputs and norm errors above 0.0001 before normalizing. It uses the smaller distance to either quaternion sign and requires a maximum angle of 0.001 degrees for the same orientation. These are numerical regression limits for a direct reset transfer. They do not apply to independent rollouts. An already incorrect source and consumer may agree. Include the raw source or a known pose as an independent control.

## Walk snapshot

```bash
python3 -B check_reset.py walk reset.npz
```

Use the first frame of an upright, Z-up AMP Walk reset with a 0.15 m vertical lift. An archive with two captures may use `--prefix before_` or `--prefix after_` for all fields except the shared times. The checker never applies a quaternion conversion in this mode.

| Field | Shape | Meaning |
| --- | --- | --- |
| times | (N,) | Matched motion sample times in seconds |
| root_q | (N, 4) | Simulator torso rotation in XYZW |
| body_delta | (N, 4, 3) | World-space hand, hand, foot and foot offsets from the torso in metres |
| obs | (N, 81) | Measured policy input at reset |
| target | (N, 81) | Corresponding first reference frame |

Each start requires a positive vertical component of the rotated local Z axis and both feet below the torso. With zero-based indexing, the check compares joint angles in columns 0 through 27, the height difference in column 56, rotated X and Z basis vectors in columns 57 through 62 for both observations, and policy offsets in columns 69 through 80. The absolute consistency tolerance is 0.00001 in each field's units. Mean and P95 hand and foot RMSE summarize the per-start RMS of 12 coordinate errors against the reference. These descriptive errors have no task-specific gate here.

This snapshot checks the reset convention and selected observation fields. It cannot establish that all rotations were loaded correctly, verify the subsequent reset schedule or establish walking quality over time. Other motions can start in inverted poses and need their own posture contract.
