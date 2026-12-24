# MuJoCo Warp linear solver checks

Check saved G1 inertia or implicit integration systems against a CPU float64
solve. Both candidate outputs must come from exactly the same matrices, right
hand sides and world order. This module reads previously captured results. It
does not run MuJoCo Warp, time kernels or change any simulator settings.

Use Python 3.10+ and NumPy 1.22+ from this directory.

## Run CPU controls

```bash
python -B -m unittest discover -s . -p 'test_*.py'
python -B -c 'from test_solver_precision import packed_example, np; np.savez("demo.npz", **packed_example())'
python -B solver_precision.py demo.npz --limit 1e-6
```

The example has two hand-solved systems. Controls exercise a synthetic batch
with 43 degrees of freedom, one incorrect world, two solvers agreeing on an
incorrect result, malformed packed rows, invalid matrices and incomplete CSVs.
The example limit applies only to the demonstration.

## Replay a captured batch

Record one control step and one system type per trusted NPZ. Save floating-point
arrays in the precision originally used by the backend. Do not use object arrays.
Copy the matrix and right hand side before an in-place factorization and wait
for device completion before copying the two output vectors.

| Field | Shape and meaning |
| --- | --- |
| `rhs` | B by D, one right hand side per world |
| `dense` | B by D, recorded dense solution |
| `sparse` | B by D, recorded sparse solution |
| `matrix` | B by D by D full symmetric matrix or B by P packed lower triangle |
| `M_rownnz` | Packed only. D integer row lengths, summing to P |
| `M_colind` | Packed only. P zero-based column indices in row order |

The packed format stores each lower entry at most once and includes every
diagonal. Expand a different backend layout to full matrices before scoring.
For example, inside a capture script where all four variables are host arrays,
write the full systems and run the scorer separately.

```python
import numpy as np

np.savez("systems.npz", matrix=A, rhs=b, dense=x_dense, sparse=x_sparse)
```

```bash
python -B solver_precision.py systems.npz
```

The scorer checks symmetry and positive definiteness, then solves each system
in float64. For candidate x, reference r, right hand side b and dense output d,
it computes the following per-world L2 ratios. Denominators have a floor of
1e-12 to handle zero vectors.

- Relative solution error is the norm of x minus r divided by the norm of r.
- Relative residual is the norm of A x minus b divided by the norm of b.
- Relative difference from dense is the norm of x minus d divided by the norm of d.

The JSON contains the median, P99 and maximum solution error, maximum residual,
maximum difference from dense and zero-based worst world indices. It also gives
the largest absolute component difference from dense. Ill-conditioned systems
can have small residuals and large forward errors. Inspect both metrics.

## Audit the archived G1 summary

```bash
python -B solver_precision.py --summary inertia-check.csv
```

Supply the archived G1 solver CSV separately. This mode expects dense and sparse results for inertia and implicit systems
at control steps 2 and 20. It checks row completeness, quantile ordering,
nonnegative finite metrics and zero dense self-differences. It summarizes
recorded values only. A CSV cannot recover the original matrices, identify a
bad world, or reproduce the accelerator run.

Both modes report measurements without a pass threshold by default. Supply
`--limit` to enforce a preselected nonnegative upper bound on the three
relative maxima for each method. The absolute component difference has no
implicit threshold. Exit 0 means the requested checks completed within any
supplied limit. Exit 1 indicates a limit violation and exit 2 indicates an
input or numerical error.

These checks cover isolated linear solves. Assess contact handling, trajectory
stability, reward and policy quality separately under matched conditions.
