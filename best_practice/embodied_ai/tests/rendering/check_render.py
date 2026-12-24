"""Compare aligned Gaussian RGB-D frames, including missing points and large errors."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as src:
        return {k: src[k] for k in ("rgb", "z", "xyz", "alpha", "risk") if k in src}


def validate(frame):
    rgb, z, xyz = (frame[k] for k in ("rgb", "z", "xyz"))
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 7 or rgb.dtype != np.uint8:
        raise ValueError("expected uint8 RGB with shape (H, W, 3), height and width at least 7")
    if xyz.shape != rgb.shape or z.shape != rgb.shape[:2] or z.dtype.kind != "f" or xyz.dtype.kind != "f":
        raise ValueError("expected floating point XYZ and axial depth at RGB resolution")
    hits = np.isfinite(xyz).all(axis=-1)
    if not np.isnan(xyz[~hits]).all() or not np.isfinite(z[hits]).all() or (z[hits] <= 0).any():
        raise ValueError("expected finite points with positive depth, or three NaNs for a miss")
    if "alpha" in frame:
        a = frame["alpha"]
        if a.shape != z.shape or a.dtype.kind != "f" or not ((a >= 0) & (a <= 1)).all():
            raise ValueError("expected per-pixel opacity in [0, 1]")
    if "risk" in frame and (frame["risk"].shape != z.shape or frame["risk"].dtype.kind != "b"):
        raise ValueError("expected one boolean risk flag per pixel")
    return hits


def mean7(x):
    sums = np.pad(x, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    return (sums[7:, 7:] - sums[7:, :-7] - sums[:-7, 7:] + sums[:-7, :-7]) / 49


def ssim(a, b):
    # Same valid windows and sample covariance as the Gaussian Splats recipe.
    a, b = a.astype(float), b.astype(float)
    u, v = mean7(a), mean7(b)
    cov = (mean7(a * b) - u * v) * (49 / 48)
    var = (mean7(a * a + b * b) - u * u - v * v) * (49 / 48)
    values = (2*u*v + 6.5025) * (2*cov + 58.5225) / ((u*u + v*v + 6.5025) * (var + 58.5225))
    return float(values.mean())


def discontinuity(frame, mask):
    """Label valid pixels with an adjacent miss or a depth jump over one meter."""
    out = np.zeros_like(mask)
    z = np.where(mask, frame["z"], 0).astype(float)
    for axis in (0, 1):
        a, b = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
        if axis:
            a, b = a[::-1], b[::-1]
        edge = (mask[a] != mask[b]) | (np.abs(z[a] - z[b]) > 1)
        out[a] |= edge
        out[b] |= edge
    return out & mask


def compare(a, b, *, flip=False):
    va, vb = validate(a), validate(b)
    if va.shape != vb.shape:
        raise ValueError("different frame sizes")
    valid = va & vb
    if not valid.any():
        raise ValueError("no shared valid XYZ points")
    x, y = a["rgb"], b["rgb"]
    depth = 1000 * np.abs(a["z"][valid].astype(float) - b["z"][valid].astype(float))
    xyz = 1000 * np.linalg.norm(a["xyz"][valid].astype(float) - b["xyz"][valid].astype(float), axis=1)
    edge = (discontinuity(a, va) | discontinuity(b, vb))[valid]
    out = dict(paired=int(valid.sum()), validity_mismatch=int((va != vb).sum()),
               ssim=ssim(x, y), max_rgb_delta=int(np.abs(x.astype(np.int16) - y).max()),
               z_p95_mm=float(np.percentile(depth, 95)), xyz_p95_mm=float(np.percentile(xyz, 95)),
               xyz_gt10mm=int((xyz > 10).sum()), xyz_gt1m=int((xyz > 1000).sum()),
               xyz_gt1m_next_to_jump_or_miss=int(((xyz > 1000) & edge).sum()))
    if flip:
        import flip_evaluator
        error, mean, _ = flip_evaluator.evaluate(
            (x / 255).astype("f"), (y / 255).astype("f"), "LDR", applyMagma=False,
            inputsRGB=True, parameters={"ppd": 67.0})
        out.update(flip_mean=float(mean), flip_p95=float(np.percentile(error, 95)))
    return out


def regression(a, b, rgb_limit=0):
    """Use only for two variants of the same software renderer at the same phase."""
    if not 0 <= rgb_limit <= 255:
        raise ValueError("RGB limit must be between 0 and 255")
    stats = compare(a, b)
    changed = []
    for k in ("z", "xyz", "alpha", "risk"):
        if k not in a or k not in b:
            raise ValueError(f"missing {k} in software comparison")
        if a[k].dtype != b[k].dtype or not np.array_equal(a[k], b[k], equal_nan=True):
            changed.append(k)
    if stats["max_rgb_delta"] > rgb_limit:
        changed.append("rgb")
    return dict(**stats, failed_channels=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["measure", "regression"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rgb-limit", type=int)
    parser.add_argument("--flip", action="store_true")
    args = parser.parse_args()
    if args.mode == "measure" and args.rgb_limit is not None:
        parser.error("--rgb-limit requires regression")
    if args.mode == "regression" and args.flip:
        parser.error("--flip requires measure")
    try:
        a, b = load(args.reference), load(args.candidate)
        if args.mode == "regression":
            report = regression(a, b, args.rgb_limit or 0)
        else:
            report = compare(a, b, flip=args.flip)
        print(json.dumps(dict(mode=args.mode, **report), indent=2, allow_nan=False))
    except (ImportError, KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    return int(bool(report.get("failed_channels")))


if __name__ == "__main__":
    raise SystemExit(main())
