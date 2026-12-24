"""Analytic pinhole test and deliberately corrupted sensor outputs."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import camera_geometry as geom
else:
    import camera_geometry as geom


def example():
    """A hand-computed fixture independent of the ray intersection implementation."""
    # The camera faces straight down. The top face is one meter away and spans
    # +/-2.25 pixels. The outer rays reach the ground at 1.25 m.
    ids = np.zeros((9, 9), dtype=np.int32)
    ids[2:7, 2:7] = 1
    return dict(depth=np.where(ids, 1., 1.25), instance=ids, semantic=ids.copy(),
                mesh=ids.copy(), K=np.array([[18., 0, 4.5], [0, 18., 4.5], [0, 0, 1]]),
                eye=np.array([0., 0., 1.25]), basis=np.diag([1., -1., -1.]),
                poses=np.array([[0., 0., 0.125, 0., 0., 0., 1.]]), kinds=np.array([1]))


class CameraGeometryTests(unittest.TestCase):
    def test_exact_projection(self):
        result = geom.score(**example())
        self.assertTrue(result["passed"])
        self.assertEqual(result["foreground_pixels"], 25)
        self.assertEqual(result["interior_pixels"], 9)
        self.assertEqual(result["max_mm"], 0)

    def test_axial_depth_not_euclidean_range(self):
        data = example()
        y, x = np.indices((9, 9))
        data["depth"] *= np.sqrt(1 + ((x - 4) ** 2 + (y - 4) ** 2) / 18**2)
        result = geom.score(**data)
        self.assertEqual(result["errors"]["depth"], 80)
        self.assertEqual(result["bad_interior_pixels"], 8)

    def test_each_label_channel_and_boundary(self):
        for channel in ("semantic", "instance", "mesh"):
            with self.subTest(channel=channel):
                data = example()
                data[channel][2, 2] = 0
                result = geom.score(**data)
                self.assertFalse(result["passed"])
                self.assertEqual(result["errors"][channel], 1)
                self.assertEqual(result["bad_interior_pixels"], 0)

    def test_nearest_solid_wins(self):
        data = example()
        # Add a cube directly below the first. The upper cube occludes it.
        data["eye"][2] += 0.25
        data["poses"][0, 2] += 0.25
        data["poses"] = np.vstack((data["poses"], example()["poses"]))
        data["kinds"] = np.array([1, 1])
        data["depth"][data["instance"] == 0] = 1.5
        self.assertTrue(geom.score(**data)["passed"])
        data["poses"] = data["poses"][::-1]
        result = geom.score(**data)
        self.assertEqual(result["errors"]["depth"], 0)
        self.assertEqual(result["errors"]["instance"], 25)

    def test_caps_and_cone_slope(self):
        data = example()
        for kind in (2, 3):
            depth, ids = geom.visible((9, 9), data["K"], data["eye"], data["basis"],
                                      data["poses"], np.array([kind]))
            self.assertAlmostEqual(depth[4, 4], 1.)
            self.assertEqual(ids[4, 5], 1)
            # Pixel one unit to the right is on a cone side or a cylinder cap.
            want = 1 / (1 - 0.25 / (18 * 0.1)) if kind == 2 else 1.
            self.assertAlmostEqual(depth[4, 5], want)

    def test_pose_and_calibration_faults(self):
        for field, index in (("K", (0, 2)), ("poses", (0, 0))):
            data = example()
            data[field][index] += 1 if field == "K" else 0.1
            self.assertFalse(geom.score(**data)["passed"])

    def test_reject_invalid_data(self):
        for field, index, value in (("depth", (4, 4), np.nan), ("depth", (0, 0), 0),
                                    ("poses", (0, 6), 0), ("basis", (2, 2), 1),
                                    ("kinds", 0, 99)):
            data = example()
            data[field][index] = value
            with self.assertRaises(ValueError):
                geom.score(**data)
        with self.assertRaises(ValueError):
            geom.score(**example(), tolerance_mm=np.nan)

    def test_packed_colors(self):
        channel = geom.CHANNELS[1]
        rgba = np.zeros((2, 480, 640, 4), dtype=np.uint8)
        table = {channel: {"idToLabels": {"(0, 0, 0, 0)": "BACKGROUND",
                                          "(4, 2, 1, 255)": "/World/Objects/Obj_07/mesh"}}}
        rgba[0, 0, 0] = [4, 2, 1, 255]
        self.assertEqual(geom.decode(rgba, table, channel)[0, 0, 0], 8)
        rgba[0, 0, 0, 0] = 1
        with self.assertRaises(ValueError):
            geom.decode(rgba, table, channel)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / "demo.npz"
            data = example()
            for code, delta in ((0, 0), (1, 0.002), (2, np.nan)):
                data["depth"][4, 4] = 1 + delta
                np.savez(frame, **data)
                with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                    self.assertEqual(geom.main([str(frame)]), code)
                if code != 2:
                    self.assertEqual(json.loads(stdout.getvalue())["passed"], code == 0)


if __name__ == "__main__":
    unittest.main()
