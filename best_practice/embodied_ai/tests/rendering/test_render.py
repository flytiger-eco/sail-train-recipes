"""Small aligned and deliberately corrupted RGB-D pairs for CPU checks."""

import unittest

import numpy as np

from check_render import compare, regression


def plane():
    y, x = np.mgrid[-4:5, -4:5]
    return dict(rgb=np.full((9, 9, 3), 100, np.uint8),
                z=np.ones((9, 9), np.float32),
                xyz=np.stack((x / 9, y / 9, np.ones_like(y)), -1).astype(np.float32),
                alpha=np.ones((9, 9), np.float32), risk=np.zeros((9, 9), bool))


class RenderChecks(unittest.TestCase):
    def test_identity_with_shared_miss(self):
        a, b = plane(), plane()
        for f in (a, b):
            f["xyz"][0, 0] = np.nan
            f["z"][0, 0] = np.inf
        r = regression(a, b)
        self.assertEqual(r["paired"], 80)
        self.assertEqual(r["ssim"], 1)
        self.assertEqual(r["failed_channels"], [])

    def test_color_delta_is_signed_before_absolute_value(self):
        a, b = plane(), plane()
        a["rgb"][0, 0, 0] = 0
        b["rgb"][0, 0, 0] = 255
        self.assertEqual(regression(a, b, 1)["max_rgb_delta"], 255)
        self.assertLess(compare(a, b)["ssim"], 1)
        b["rgb"][0, 0, 0] = 1
        self.assertEqual(regression(a, b)["failed_channels"], ["rgb"])
        self.assertEqual(regression(a, b, 1)["failed_channels"], [])

    def test_geometry_channels_survive_rgb_tolerance(self):
        a, b = plane(), plane()
        b["alpha"][1, 1] = 0.9
        b["risk"][3, 3] = True
        b["z"][1, 1] += 0.2
        self.assertEqual(regression(a, b, 1)["failed_channels"], ["z", "alpha", "risk"])

    def test_missing_flags_do_not_silently_pass(self):
        a = plane()
        del a["risk"]
        with self.assertRaises(ValueError):
            regression(a, plane())

    def test_tail_survives_perfect_p95(self):
        a, b = plane(), plane()
        b["z"][4, 4] = 3
        b["xyz"][4, 4, 2] = 3
        r = compare(a, b)
        self.assertEqual((r["xyz_p95_mm"], r["xyz_gt1m"], r["xyz_gt1m_next_to_jump_or_miss"]), (0, 1, 1))
        self.assertEqual(r["ssim"], 1)
        self.assertEqual(regression(a, b)["failed_channels"], ["z", "xyz"])

    def test_no_wrap_at_image_border(self):
        a, b = plane(), plane()
        b["xyz"][0, 0, 0] += 2
        b["xyz"][0, -1] = np.nan
        r = compare(a, b)
        self.assertEqual(r["validity_mismatch"], 1)
        self.assertEqual(r["xyz_gt1m"], 1)
        self.assertEqual(r["xyz_gt1m_next_to_jump_or_miss"], 0)

    def test_units_and_thresholds(self):
        a, b = plane(), plane()
        b["xyz"][..., 2] += 0.125
        b["z"] += 0.125
        r = compare(a, b)
        self.assertEqual((r["xyz_p95_mm"], r["z_p95_mm"], r["xyz_gt10mm"]), (125, 125, 81))

    def test_corrupt_and_empty_geometry(self):
        for key, idx in [("z", (0, 0)), ("xyz", (1, 1, 2)), ("alpha", (0, 0)), ("xyz", ...)]:
            b = plane()
            b[key][idx] = np.nan
            with self.assertRaises(ValueError):
                compare(plane(), b)

    def test_incompatible_views(self):
        a = plane()
        with self.assertRaises(ValueError):
            compare(a, {k: v[1:] for k, v in a.items()})


if __name__ == "__main__":
    unittest.main()
