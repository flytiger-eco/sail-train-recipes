"""Audit paired quaternions or an AMP Walk reset snapshot without a simulator."""

import argparse
import json
import sys
from zipfile import BadZipFile

import numpy as np


def array(value, name, tail, count=None):
    raw = np.asarray(value)
    if raw.ndim != len(tail) + 1 or raw.shape[1:] != tail or len(raw) == 0:
        raise ValueError(f"{name} requires nonempty rows of shape {tail}")
    if count is not None and len(raw) != count:
        raise ValueError(f"{name} has a different row count")
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    data = raw.astype(np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains nonfinite values")
    return data


def quaternion(value, name, count=None):
    q = array(value, name, (4,), count)
    if np.any(abs(np.linalg.norm(q, axis=1) - 1) > 1e-4):
        raise ValueError(f"{name} has non-unit quaternions")
    return q


def check_pairs(source, root_q, order):
    """The measured simulator orientation always uses XYZW."""
    a = quaternion(source, "source_q")
    b = quaternion(root_q, "root_q", len(a))
    if order == "wxyz":
        a = a[:, [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError("Declare the source order as wxyz or xyzw")
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    # Shortest chord on the unit sphere, with antipodes representing one orientation.
    chord = np.minimum(np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1))
    angles = np.degrees(4 * np.arcsin(chord / 2))
    return {
        "passed": bool(np.all(angles <= 0.001)),
        "starts": len(a),
        "source_order": order,
        "max_angle_deg": float(angles.max()),
        "p95_angle_deg": float(np.percentile(angles, 95)),
        "failed_rows": int(np.count_nonzero(angles > 0.001)),
    }


def check_walk(data, prefix=""):
    """Check the upright walk layout with a fixed vertical lift at reset."""
    times = array(data["times"], "times", ())
    if (times < 0).any():
        raise ValueError("Negative reset time")
    n = len(times)
    q = quaternion(data[prefix + "root_q"], "root_q", n)
    obs = array(data[prefix + "obs"], "obs", (81,), n)
    target = array(data[prefix + "target"], "target", (81,), n)
    delta = array(data[prefix + "body_delta"], "body_delta", (4, 3), n)
    x, y, z, w = q.T
    # Columns X and Z of the active rotation, as stored in the two observations.
    basis = np.column_stack((
        1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y),
        2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y),
    ))
    upright = (basis[:, 5] > 0) & (delta[:, 2:, 2] < 0).all(axis=1)
    errors = {
        "policy_basis": np.abs(obs[:, 57:63] - basis),
        "expert_basis": np.abs(target[:, 57:63] - basis),
        "joint_angles": np.abs(obs[:, :28] - target[:, :28]),
        "lift_m": np.abs(obs[:, 56] - target[:, 56] - 0.15),
        "policy_offsets_m": np.abs(obs[:, 69:81] - delta.reshape(n, 12)),
    }
    peaks = {name: float(values.max()) for name, values in errors.items()}
    offsets = delta - target[:, 69:81].reshape(n, 4, 3)
    rmse = np.sqrt(np.mean(offsets**2, axis=(1, 2))) * 1000
    return {
        "passed": bool(upright.all() and max(peaks.values()) <= 1e-5),
        "starts": n,
        "upright": int(upright.sum()),
        "max_abs_error": peaks,
        "mean_effector_rmse_mm": float(rmse.mean()),
        "p95_effector_rmse_mm": float(np.percentile(rmse, 95)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pairs = modes.add_parser("pairs", help="Compare captured source and simulator rotations")
    pairs.add_argument("archive")
    pairs.add_argument("--source-order", choices=("wxyz", "xyzw"), required=True)
    walk = modes.add_parser("walk", help="Check the Humanoid AMP Walk reset layout")
    walk.add_argument("archive")
    walk.add_argument("--prefix", default="", choices=("before_", "after_"))
    args = parser.parse_args(argv)
    try:
        archive = np.load(args.archive, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected an NPZ archive")
        with archive as data:
            if args.mode == "pairs":
                result = check_pairs(data["source_q"], data["root_q"], args.source_order)
            else:
                result = check_walk(data, args.prefix)
        print(json.dumps(result, allow_nan=False, indent=2))
        return int(not result["passed"])
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
        print(f"Invalid reset data: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
