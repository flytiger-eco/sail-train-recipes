"""Compare a saved RGB image or RGB-D frame to a matching baseline."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import flip_evaluator as flip


def read(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in ("rgb", "xyz", "z") if key in data}
    with Image.open(path) as image:
        return {"rgb": np.asarray(image.convert("RGB"))}


def mean7(a):
    total = np.pad(a, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    return (total[7:, 7:] - total[7:, :-7] - total[:-7, 7:] + total[:-7, :-7]) / 49


def score(baseline, candidate):
    a, b = (frame["rgb"] for frame in (baseline, candidate))
    if (
        a.dtype != np.uint8
        or b.dtype != np.uint8
        or a.shape != b.shape
        or a.ndim != 3
        or a.shape[2] != 3
        or min(a.shape[:2]) < 7
    ):
        raise ValueError("Expected matching uint8 RGB frames at least 7 by 7")
    a, b = a.astype(float), b.astype(float)
    u, v = mean7(a), mean7(b)
    cov = (mean7(a * b) - u * v) * (49 / 48)
    var = (mean7(a * a + b * b) - u * u - v * v) * (49 / 48)
    ssim = (2 * u * v + 6.5025) * (2 * cov + 58.5225) / ((u * u + v * v + 6.5025) * (var + 58.5225))
    err, mean, _ = flip.evaluate(
        (a / 255).astype("f"),
        (b / 255).astype("f"),
        "LDR",
        applyMagma=False,
        inputsRGB=True,
        parameters={"ppd": 67.0},
    )
    out = dict(ssim=float(ssim.mean()), flip_mean=float(mean), flip_p95=float(np.percentile(err, 95)))
    if not all("xyz" in d and "z" in d for d in (baseline, candidate)):
        return out
    for d in (baseline, candidate):
        if d["xyz"].shape != a.shape or d["z"].shape != a.shape[:2]:
            raise ValueError("Depth or XYZ dimensions differ from RGB")
    x, y = (d["xyz"].astype(float) for d in (baseline, candidate))
    kx, ky = (np.isfinite(p).all(axis=2) for p in (x, y))
    k = kx & ky
    if not k.any():
        raise ValueError("No paired camera-space points")
    dist = np.linalg.norm(x[k] - y[k], axis=1) * 1000
    z = np.abs(candidate["z"][k].astype(float) - baseline["z"][k]) * 1000
    if not np.isfinite(z).all():
        raise ValueError("Invalid paired depth")
    out.update(
        paired=int(k.sum()),
        validity_mismatch=int((kx != ky).sum()),
        z_p95_mm=float(np.percentile(z, 95)),
        xyz_p95_mm=float(np.percentile(dist, 95)),
        xyz_gt10mm=int((dist > 10).sum()),
        xyz_gt1m=int((dist > 1000).sum()),
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(read(args.baseline), read(args.candidate)), indent=2, allow_nan=False))
