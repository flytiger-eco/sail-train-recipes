"""Score recorded axial depth and visible labels against opaque display solids."""
import argparse
import json
from pathlib import Path
import random
import re
import sys

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rotation(quat):
    """Convert a unit XYZW quaternion to an active rotation."""
    norm = np.linalg.norm(quat)
    require(np.isclose(norm, 1, rtol=0, atol=1e-5), "Invalid XYZW quaternion")
    x, y, z, w = quat / norm
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def planes(kind):
    """Local half-spaces n dot point <= offset for the display mesh."""
    if kind == 1:
        return np.vstack((np.eye(3), -np.eye(3))), np.full(6, 0.125)
    radius = {2: 0.1, 3: 0.25}[kind]
    angles = (2 * np.arange(10) + 1) * np.pi / 10
    apothem = radius * np.cos(np.pi / 10)
    slope = apothem / 0.25 if kind == 2 else 0
    sides = np.stack((np.cos(angles), np.sin(angles), np.full(10, slope)), axis=1)
    normals = np.vstack((sides, [0, 0, 1], [0, 0, -1]))
    return normals, np.r_[np.full(10, apothem - 0.125 * slope), 0.125, 0.125]


def visible(shape, K, eye, basis, poses, kinds):
    """Clip pixel-center rays against each solid, retaining the closest hit."""
    require(K.shape == (3, 3) and K[0, 0] > 0 and K[1, 1] > 0 and
            np.array_equal(K[2], [0, 0, 1]) and K[0, 1] == K[1, 0] == 0,
            "Expected standard pinhole intrinsics")
    require(eye.shape == (3,) and basis.shape == (3, 3) and
            np.allclose(basis.T @ basis, np.eye(3), atol=1e-6, rtol=0)
            and np.linalg.det(basis) > 0, "Invalid camera pose")
    require(poses.ndim == 2 and poses.shape[1] == 7 and len(poses) > 0 and
            kinds.shape == (len(poses),) and kinds.dtype.kind in "iu" and
            np.isin(kinds, [1, 2, 3]).all(), "Expected poses and one kind per object")
    require(all(np.isfinite(a).all() for a in (K, eye, basis, poses)), "Nonfinite geometry")
    y, x = np.indices(shape)
    # Unnormalized directions have unit camera Z, so the ray parameter is axial depth.
    rays = (basis[:, 2] + ((x + 0.5 - K[0, 2]) / K[0, 0])[..., None] * basis[:, 0]
            + ((y + 0.5 - K[1, 2]) / K[1, 1])[..., None] * basis[:, 1])
    require(eye[2] > 0 and (rays[..., 2] < 0).all(), "All rays must intersect the ground")
    best = -eye[2] / rays[..., 2]
    ids = np.zeros(shape, dtype=int)
    for index, (pose, kind) in enumerate(zip(poses, kinds), 1):
        center, axes = pose[:3], rotation(pose[3:])
        normals, offsets = planes(kind)
        gaps = offsets - normals @ (axes.T @ (eye - center))
        require((gaps < 0).any(), "Camera must be outside each object")
        # Restrict work to a conservative projection of the local bounding box.
        half = np.array([{1: 0.125, 2: 0.1, 3: 0.25}[kind]] * 2 + [0.125])
        corners = (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1) * half
        bounds = (center - eye + corners @ axes.T) @ basis
        require(bounds[:, 2].min() > 0, "Object bounds must be ahead of the camera")
        screen = bounds[:, :2] / bounds[:, 2:] * K.diagonal()[:2] + K[:2, 2]
        x0, y0 = np.maximum(0, np.floor(screen.min(axis=0)).astype(int))
        x1, y1 = np.minimum(shape[::-1], np.ceil(screen.max(axis=0)).astype(int))
        if x0 >= x1 or y0 >= y1:
            continue
        roi = np.s_[y0:y1, x0:x1]
        local = rays[roi] @ axes
        near = np.zeros_like(best[roi])
        far = np.full_like(near, np.inf)
        for normal, gap in zip(normals, gaps):
            den = local @ normal
            t = np.divide(gap, den, out=np.zeros_like(den), where=den != 0)
            np.maximum(near, t, out=near, where=den < 0)
            np.minimum(far, t, out=far, where=den > 0)
            if gap < 0:
                far[den == 0] = -np.inf
        hit = (near <= far) & (near < best[roi])
        best[roi][hit] = near[hit]
        ids[roi][hit] = index
    return best, ids


def score(depth, instance, semantic, K, eye, basis, poses, kinds, mesh=None, tolerance_mm=1.0):
    require(np.isfinite(tolerance_mm) and tolerance_mm >= 0, "Invalid depth tolerance")
    require(depth.ndim == 2 and min(depth.shape) >= 3 and depth.dtype.kind == "f"
            and np.isfinite(depth).all() and (depth > 0).all(), "Invalid axial depth")
    labels = [instance, semantic] + ([] if mesh is None else [mesh])
    require(all(a.shape == depth.shape and a.dtype.kind in "iu" for a in labels),
            "Expected integer label planes matching depth")
    expected, ids = visible(depth.shape, K, eye, basis, poses, kinds)
    fg = ids != 0
    require(fg.any(), "No visible object pixels in reference")
    interior = np.zeros_like(fg)
    patch = np.lib.stride_tricks.sliding_window_view(ids, (3, 3))
    interior[1:-1, 1:-1] = patch.min(axis=(-1, -2)) == patch.max(axis=(-1, -2))
    core = fg & interior
    delta = np.abs(depth - expected) * 1000
    bad = {
        "depth": delta > tolerance_mm,
        "instance": instance != ids,
        "semantic": semantic != np.r_[0, kinds][ids],
    }
    if mesh is not None:
        bad["mesh"] = mesh != ids
    union = np.logical_or.reduce(list(bad.values()))
    return {
        "passed": not union.any(), "tolerance_mm": tolerance_mm,
        "pixels": ids.size, "foreground_pixels": int(fg.sum()), "interior_pixels": int(core.sum()),
        "errors": {name: int(mask.sum()) for name, mask in bad.items()},
        "bad_pixels": int(union.sum()), "bad_interior_pixels": int((union & core).sum()),
        "foreground_p95_mm": float(np.percentile(delta[fg], 95)),
        "interior_max_mm": float(delta[core].max()) if core.any() else None,
        "max_mm": float(delta.max()),
    }


CHANNELS = ("semantic_segmentation", "instance_segmentation", "instance_id_segmentation_fast")


def decode(rgba, table, channel):
    require(rgba.shape == (2, 480, 640, 4) and rgba.dtype == np.uint8,
            f"Invalid packed image for {channel}")
    codes = np.ascontiguousarray(rgba).view("<u4")[..., 0]
    result = np.full(codes.shape, -1, dtype=int)
    seen = set()
    for color, label in table[channel]["idToLabels"].items():
        require(re.fullmatch(r"\(\d{1,3}(?:, *\d{1,3}){3}\)", color), "Invalid color")
        values = list(map(int, color[1:-1].split(",")))
        code = sum(v << (8 * i) for i, v in enumerate(values))
        require(max(values) <= 255 and code not in seen, "Invalid or duplicate color")
        seen.add(code)
        if channel == CHANNELS[0]:
            number = {"BACKGROUND": 0, "UNLABELLED": 0, "cube": 1, "cone": 2,
                      "cylinder": 3}[label["class"]]
        elif label in ("UNLABELLED", "BACKGROUND") or label.startswith("/World/defaultGroundPlane/"):
            number = 0
        else:
            match = re.fullmatch(r"/World/Objects/Obj_0([0-7])(?:/.*)?", label)
            require(match, "Unexpected object path")
            number = int(match[1]) + 1
        result[codes == code] = number
    require((result >= 0).all(), f"Unknown color in {channel}")
    return result


def tutorial(path, seed, tolerance_mm):
    """Load one two-view tutorial frame, checking independent scene inputs."""
    step = re.fullmatch(r"f([1-9][0-9]*)\.npz", path.name)
    require(step, "Expected fN.npz")
    trace = np.load(path.with_name("poses.npy"), allow_pickle=False)
    table = json.loads(path.with_name(f"info{step[1]}.json").read_text())
    rng = random.Random(seed)
    kinds = []
    for _ in range(8):
        for _ in range(3):  # Tutorial draws three color components before each type.
            rng.random()
        kinds.append(rng.choice((1, 2, 3)))
    with np.load(path, allow_pickle=False) as frame:
        poses = frame["poses"].astype(float)
        require(poses.shape == (8, 7) and np.array_equal(poses, trace[int(step[1]) - 1]),
                "Frame and trajectory disagree")
        semantic, instance, mesh = [decode(frame[k], table, k) for k in CHANNELS]
        depth = frame["distance_to_image_plane"]
        require(depth.shape == (2, 480, 640, 1), "Invalid tutorial depth shape")
        focal = 640 * 24 / 20.955
        K = np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1]])
        for i, sign in enumerate((1, -1)):
            eye = np.array([sign, sign, 1.0]) * 2.5
            ahead = -eye / np.linalg.norm(eye)
            right = np.cross(ahead, [0, 0, 1])
            right /= np.linalg.norm(right)
            basis = np.column_stack((right, np.cross(ahead, right), ahead))
            if "cameras" in frame:
                vector = frame["cameras"][i].astype(float)
                origin, observed = vector[:3], rotation(vector[3:]) * [1, -1, -1]
            else:
                origin, observed = frame["cam"][i], rotation(frame["rot"][i].astype(float))
            require(np.allclose(frame["K"][i], K, atol=1e-4, rtol=0) and
                    np.allclose(eye, origin, atol=1e-6, rtol=0) and
                    np.allclose(basis, observed, atol=1e-6, rtol=0), "Unexpected tutorial calibration")
            yield score(depth[i, ..., 0], instance[i], semantic[i], K, eye, basis,
                        poses, np.array(kinds), mesh[i], tolerance_mm)


def portable(path, tolerance_mm):
    with np.load(path, allow_pickle=False) as frame:
        args = {k: frame[k] for k in ("depth", "instance", "semantic", "K", "eye",
                                       "basis", "poses", "kinds")}
        if "mesh" in frame:
            args["mesh"] = frame["mesh"]
        yield score(**args, tolerance_mm=tolerance_mm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, nargs="+")
    parser.add_argument("--tutorial-seed", type=int, help="Read packed dual-view tutorial frames")
    parser.add_argument("--tolerance-mm", type=float, default=1.0)
    args = parser.parse_args(argv)
    failed = False
    for path in args.frames:
        try:
            views = (portable(path, args.tolerance_mm) if args.tutorial_seed is None
                     else tutorial(path, args.tutorial_seed, args.tolerance_mm))
            for index, report in enumerate(views):
                failed |= not report["passed"]
                print(json.dumps(dict(frame=path.name, view=index, **report), allow_nan=False))
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            print(f"{path.name}: {exc}", file=sys.stderr)
            return 2
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
