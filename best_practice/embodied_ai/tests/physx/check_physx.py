"""Compare paired PhysX drop traces without launching the simulator."""

import argparse
import json
from zipfile import BadZipFile

import numpy as np


def _capture(data, prefix, layouts, warmups):
    pose, velocity, counts = (data[f"{prefix}_{k}"] for k in ("pose", "velocity", "counts"))
    if pose.ndim != 4 or pose.shape[0] != layouts or pose.shape[-1] != 7:
        raise ValueError(f"{prefix}: expected layout, sample, body, pose")
    _, samples, bodies, _ = pose.shape
    if samples < 2 or bodies < 1 or velocity.shape != (layouts, bodies, 6):
        raise ValueError(f"{prefix}: missing samples or invalid reset velocity shape")
    if counts.shape != (layouts, samples - 1 + warmups, bodies, bodies + 1):
        raise ValueError(f"{prefix}: contact dimensions disagree with warmups or poses")
    if counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError(f"{prefix}: expected non-negative integer counts")
    pairs = counts[..., :-1]
    if pairs.diagonal(axis1=-2, axis2=-1).any() or not np.array_equal(pairs, pairs.swapaxes(-1, -2)):
        raise ValueError(f"{prefix}: invalid body pairs")
    for x in (velocity, pose):
        if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(f"{prefix}: invalid state")
    p = pose.astype(float)
    if np.max(abs(np.linalg.norm(p[..., 3:], axis=-1) - 1)) > 1e-5:
        raise ValueError(f"{prefix}: non-unit quaternion")
    return p, velocity.astype(float), counts


def _first(counts):
    hits = np.flatnonzero(counts.any(axis=(1, 2)))
    return int(hits[0]) + 1 if hits.size else None


def _angular_gap(a, b):
    # Unit quaternions q and -q represent the same rotation.
    qa, qb = (x[..., 3:] / np.linalg.norm(x[..., 3:], axis=-1, keepdims=True) for x in (a, b))
    chord = np.minimum(np.linalg.norm(qa - qb, axis=-1), np.linalg.norm(qa + qb, axis=-1))
    return np.degrees(4 * np.arcsin(np.minimum(1, chord / 2)))


def compare(data, candidate="candidate", warmups=2, hz=60.0, gravity=9.81,
            gravity_tol=1e-4, max_mm=None, max_deg=None, require_flight=False):
    """Check free drop controls and first contact. Optional limits cover every pose."""
    if candidate == "baseline" or not candidate:
        raise ValueError("choose a distinct candidate prefix")
    if warmups < 0 or hz <= 0 or gravity <= 0:
        raise ValueError("invalid warmup count, sampling frequency or gravity")
    for value in (gravity_tol, gravity, hz, max_mm, max_deg):
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError("limits and rates must be finite and non-negative")
    seeds = data["seed"]
    if seeds.ndim != 1 or seeds.dtype.kind not in "iu" or not seeds.size or np.unique(seeds).size != seeds.size:
        raise ValueError("expected distinct integer seeds")
    a, u, ca = _capture(data, "baseline", seeds.size, warmups)
    b, v, cb = _capture(data, candidate, seeds.size, warmups)
    if a.shape != b.shape:
        raise ValueError("mismatched trace dimensions")

    rows = []
    for i, seed in enumerate(seeds):
        failed = []
        first, other = _first(ca[i]), _first(cb[i])
        if first is None or other is None:
            failed.append("missing_contact")
        elif first != other:
            failed.append("first_update")
        elif not np.array_equal(ca[i, first - 1], cb[i, first - 1]):
            failed.append("first_counts")
        differences = np.flatnonzero((ca[i] != cb[i]).any(axis=(1, 2)))
        delta = np.linalg.norm(a[i, ..., :3] - b[i, ..., :3], axis=-1) * 1000
        deg = _angular_gap(a[i], b[i])
        reset_equal = bool(delta[0].max() == 0 and deg[0].max() == 0 and np.array_equal(u[i], v[i]))
        # Pose 0 follows all warmups. A hit during warmup can already change reset.
        stop = max(0, min(t or a.shape[1] + warmups for t in (first, other)) - warmups)
        if stop and not reset_equal:
            failed.append("reset")
        if stop and (delta[:stop].any() or deg[:stop].any()):
            failed.append("precontact_pose")
        flight = {}
        if stop >= 3:
            for name, pose, vel in (("baseline", a[i], u[i]), ("candidate", b[i], v[i])):
                xyz = pose[:stop, :, :3]
                g = -np.diff(xyz[..., 2], n=2, axis=0).mean(axis=0) * hz**2
                flight[name] = {"mean_gravity": float(g.mean()), "worst_body_error": float(abs(g - gravity).max())}
                if flight[name]["worst_body_error"] > gravity_tol:
                    failed.append(name + "_gravity")
                if vel[:, :2].any() or (xyz[..., :2] != xyz[0, :, :2]).any():
                    failed.append(name + "_horizontal_motion")
        if max_mm is not None and delta.max() > max_mm:
            failed.append("position")
        if max_deg is not None and deg.max() > max_deg:
            failed.append("orientation")
        frame, body = np.unravel_index(delta.argmax(), delta.shape)
        rows.append(dict(seed=int(seed), first_updates=[first, other], reset_equal=reset_equal,
                         first_count_difference=int(differences[0])+1 if differences.size else None,
                         reset_mm=float(delta[0].max()), peak_mm=float(delta.max()), end_mm=float(delta[-1].max()),
                         peak_frame=int(frame), peak_body=int(body), peak_deg=float(deg.max()),
                         flight=flight, failures=failed))
    flights = sum(bool(r["flight"]) for r in rows)
    failures = ["no_flight_control"] if require_flight and not flights else []
    return dict(layouts=len(rows), flight_controls=flights, failures=failures,
                checks_passed=not failures and not any(r["failures"] for r in rows),
                position_limit_mm=max_mm, orientation_limit_deg=max_deg, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--candidate", default="candidate", help="candidate array prefix")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--hz", type=float, default=60)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--gravity-tol", type=float, default=1e-4)
    parser.add_argument("--max-mm", type=float)
    parser.add_argument("--max-deg", type=float)
    parser.add_argument("--require-flight", action="store_true")
    options = vars(parser.parse_args(argv))
    path = options.pop("archive")
    try:
        with np.load(path, allow_pickle=False) as data, np.errstate(over="raise", invalid="raise"):
            result = compare(data, **options)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, BadZipFile, TypeError, ArithmeticError, EOFError) as exc:
        parser.error(str(exc))
    return 0 if result["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
