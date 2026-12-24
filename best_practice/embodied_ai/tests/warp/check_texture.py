"""Check normalized nearest-neighbor Warp texture sampling against integer indices."""

import argparse
import hashlib
import importlib
import math
from pathlib import Path
import tempfile
import unittest


def batches():
    """Yield a width, a wrapped axis, and UV pairs. The other axis clamps."""
    yield 2, 0, [(1.25, 0.25), (0.25, 1.5)]
    yield 2, 1, [(0.25, 1.25)]
    seams = [-2.0, -1.0, 0.0, 1.0, 2.0]
    negative = [-2.125, -1.875, -1.125, -0.875, -0.375, -0.125]
    interior = [0.125, 0.375, 0.625, 0.875, 1.125]
    points = seams + negative + interior
    yield 4, 0, [(t, 0.125) for t in points]
    yield 4, 1, [(0.125, t) for t in points]


def expected(size, wrap_axis, channels, uv):
    xy = [math.floor(t * size) for t in uv]
    xy[wrap_axis] %= size
    other = 1 - wrap_axis
    xy[other] = min(size - 1, max(0, xy[other]))
    start = 1 + channels * (xy[1] * size + xy[0])
    return list(range(start, start + channels))


def verify(sample):
    """Require every returned channel, including the first and last texels."""
    count = 0
    mismatches = []
    for size, axis, coords in batches():
        for channels in (1, 2, 4):
            rows = sample(size, axis, channels, coords)
            for uv, result in zip(coords, rows, strict=True):
                wanted = expected(size, axis, channels, uv)
                for i, (value, target) in enumerate(zip(result, wanted, strict=True)):
                    count += 1
                    if value != target:
                        mismatches.append(
                            f"size={size} wrap={'uv'[axis]} uv={uv} channel={i}/{channels} "
                            f"expected={target} actual={value}"
                        )
    if count != 245:
        raise ValueError(f"Incomplete coverage ({count} channel values)")
    return mismatches


# Exact device-qualified method names from the Warp 1.17.0 test suite.
UPSTREAM = {
    "test_rounding": "rounding",
    "test_arithmetic": (
        "float_to_int_float32 unary_ops_float32 special_funcs_float32 special_funcs_2arg_float32"
    ),
    "cuda.test_texture": (
        "texture2d_nearest_interpolation texture2d_per_axis_address_modes "
        "texture2d_address_mode_tuple texture2d_wrap_linear_edge texture2d_mirror_linear_edge "
        "texture2d_linear_filter texture2d_4channel"
    ),
    "geometry.test_bvh": (
        "bvh_ray bvh_aabb bvh_refit_root_leaves bvh_ray_query_inside_and_outside_bounds"
    ),
    "geometry.test_mesh_query_ray": (
        "mesh_query_ray_edge mesh_query_ray_parallel_slab_boundaries "
        "mesh_query_ray_count_intersections mesh_query_ray_and_groups"
    ),
}


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def selected_suite():
    suite = unittest.TestSuite()
    for name, names in UPSTREAM.items():
        module = importlib.import_module(f"warp.tests.{name}")
        available = list(cases(unittest.defaultTestLoader.loadTestsFromModule(module)))
        for stem in names.split():
            method = f"test_{stem}_cuda_0"
            found = [case for case in available if case.id().split(".")[-1] == method]
            if len(found) != 1:
                raise RuntimeError(f"{name}.{method} found {len(found)} times")
            suite.addTest(found[0])
    return suite


def accepted(result):
    return (result.testsRun == 20 and result.wasSuccessful()
            and not result.skipped and not result.expectedFailures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--upstream", action="store_true", help="Also run the installed device tests")
    args = parser.parse_args()
    if args.upstream and args.device != "cuda:0":
        parser.error("--upstream requires --device cuda:0")

    import warp as wp

    with tempfile.TemporaryDirectory() as cache:
        wp.config.kernel_cache_dir = cache
        wp.init()
        device = wp.get_device(args.device)
        if args.device == "cuda:0" and (not device.is_cuda or len(wp.get_cuda_devices()) != 1):
            raise RuntimeError("Expose exactly one accelerator to the process")
        wp.set_device(device)
        header = Path(wp.__file__).resolve().parent / "native" / "texture.h"
        print("Warp", wp.__version__, "device", device,
              "texture.h SHA256", hashlib.sha256(header.read_bytes()).hexdigest())
        from texture_kernels import sample

        errors = verify(sample)
        for error in errors[:8]:
            print(error)
        print(f"{len(errors)} mismatches / 245 channel values")
        if args.upstream:
            if wp.__version__ != "1.17.0":
                raise RuntimeError("Review test names for this Warp version before running")
            result = unittest.TextTestRunner(verbosity=2).run(selected_suite())
            if not accepted(result):
                return 1
        return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
