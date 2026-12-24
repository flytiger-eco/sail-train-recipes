"""Compare captured G1 linear solves with a float64 reference or audit an archived CSV."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np


METHODS = ("dense", "sparse")
SOLUTION = "relative_solution_error_max"
RESIDUAL = "relative_residual_max"
GAP = "relative_difference_vs_dense_max"
ABSOLUTE = "max_absolute_difference_vs_dense"
MEDIAN = "relative_solution_error_median"
P99 = "relative_solution_error_p99"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def floats(data, name):
    values = np.asarray(data[name])
    require(values.dtype.kind == "f" and np.isfinite(values).all(),
            f"{name} must contain finite floating-point values")
    return values.astype(np.float64, copy=False)


def matrices(data, batch, dof):
    """Reconstruct symmetric systems from a full matrix or one packed triangle."""
    matrix = floats(data, "matrix")
    if matrix.shape == (batch, dof, dof):
        require(np.array_equal(matrix, matrix.swapaxes(1, 2)), "Full matrix is asymmetric")
        return matrix
    counts = np.asarray(data["M_rownnz"])
    cols = np.asarray(data["M_colind"])
    require(counts.shape == (dof,) and counts.dtype.kind in "iu" and
            ((counts > 0) & (counts <= dof)).all(), "Invalid packed row counts")
    require(cols.shape == (int(counts.sum()),) and cols.dtype.kind in "iu" and
            ((0 <= cols) & (cols < dof)).all(), "Invalid packed column indices")
    require(matrix.shape == (batch, len(cols)), "Incorrect packed matrix dimensions")
    rows = np.repeat(np.arange(dof), counts.astype(int))
    cols = cols.astype(int)
    require((rows == cols).sum() == dof and (rows >= cols).all()
            and len(np.unique(rows * dof + cols)) == len(cols),
            "Expected distinct lower triangle entries including every diagonal")
    dense = np.zeros((batch, dof, dof), dtype=np.float64)
    dense[:, rows, cols] = dense[:, cols, rows] = matrix
    return dense


def relative(delta, reference):
    return np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(reference, axis=-1), 1e-12)


def replay(data):
    """Use the identical recorded systems for the independent solve and both candidates."""
    rhs = floats(data, "rhs")
    require(rhs.ndim == 2 and min(rhs.shape) > 0, "Expected nonempty batch by DOF vectors")
    batch, dof = rhs.shape
    matrix = matrices(data, batch, dof)
    solutions = {name: floats(data, name) for name in METHODS}
    require(all(x.shape == rhs.shape for x in solutions.values()), "Mismatched solution shape")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        np.linalg.cholesky(matrix)  # The captured inertia and implicit systems must be SPD.
        reference = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        require(np.isfinite(reference).all(), "Nonfinite reference solution")
        stats = {}
        for method, x in solutions.items():
            err = relative(x - reference, reference)
            res = relative((matrix @ x[..., None])[..., 0] - rhs, rhs)
            diff = x - solutions["dense"]
            gap = relative(diff, solutions["dense"])
            stats[method] = {
                MEDIAN: float(np.median(err)), P99: float(np.percentile(err, 99)),
                SOLUTION: float(err.max()), RESIDUAL: float(res.max()),
                GAP: float(gap.max()), ABSOLUTE: float(np.abs(diff).max()),
                "worst_solution_index": int(np.argmax(err)),
                "worst_residual_index": int(np.argmax(res)),
            }
    return {"mode": "matrix_replay", "batch": batch, "dof": dof, "methods": stats}


def archive(path):
    """Validate the published two-step G1 table without claiming matrix access."""
    numeric = ("median_ms", MEDIAN, P99, SOLUTION, RESIDUAL, GAP, ABSOLUTE)
    keys = {"step", "system", "method", *numeric}
    expected = set(itertools.product((2, 20), ("inertia", "implicit"), METHODS))
    entries = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        require(reader.fieldnames and len(reader.fieldnames) == len(keys)
                and set(reader.fieldnames) == keys, "Unexpected solver CSV header")
        for row in reader:
            require(None not in row and None not in row.values(), "Malformed row")
            key = (int(row["step"]), row["system"], row["method"])
            require(key in expected and key not in entries, "Unknown or duplicate measurement")
            values = {k: float(row[k]) for k in numeric}
            require(all(np.isfinite(v) and v >= 0 for v in values.values())
                    and values["median_ms"] > 0, "Invalid timing or error")
            require(values[MEDIAN] <= values[P99] <= values[SOLUTION],
                    "Inconsistent solution error quantiles")
            if key[-1] == "dense":
                require(values[GAP] == values[ABSOLUTE] == 0, "Nonzero dense self-difference")
            entries[key] = values
    require(set(entries) == expected, "Missing solver measurements")
    methods = {}
    for method in METHODS:
        rows = [r for k, r in entries.items() if k[-1] == method]
        methods[method] = {k: max(r[k] for r in rows) for k in (SOLUTION, RESIDUAL, GAP, ABSOLUTE)}
    return {"mode": "summary_only", "rows": len(entries), "methods": methods}


def violations(report, limit):
    require(np.isfinite(limit) and limit >= 0, "Expected finite nonnegative limit")
    return [f"{name}.{metric}" for name, stats in report["methods"].items()
            for metric in (SOLUTION, RESIDUAL, GAP) if stats[metric] > limit]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Numeric NPZ, or CSV with --summary")
    parser.add_argument("--summary", action="store_true", help="Audit the eight-row G1 summary")
    parser.add_argument("--limit", type=float, help="Optional upper bound on all relative maxima")
    args = parser.parse_args(argv)
    try:
        if args.summary:
            report = archive(args.input)
        else:
            with np.load(args.input, allow_pickle=False) as data:
                report = replay(data)
        report["limit"] = args.limit
        if args.limit is not None:
            report["violations"] = violations(report, args.limit)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(bool(report.get("violations")))
    except (KeyError, OSError, TypeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        print(f"{args.input.name}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
