"""CPU-only regression tests using synthetic rotations and observations."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from check_reset import check_pairs, check_walk, main


IDENTITY = [[0, 0, 0, 1]]


def walk_frame():
    obs = np.zeros((1, 81))
    obs[0, 56] = 1.15
    obs[0, [57, 62]] = 1
    delta = np.array([[[0.4, 0.2, 0.1], [0.4, -0.2, 0.1], [0, 0.1, -1], [0, -0.1, -1]]])
    obs[0, 69:] = delta.ravel()
    target = obs.copy()
    target[0, 56] = 1
    return dict(times=[0.0], root_q=IDENTITY, obs=obs, target=target, body_delta=delta)


class ResetChecks(unittest.TestCase):
    def test_identity_and_unconverted_half_turn(self):
        q = [[1, 0, 0, 0]]
        self.assertTrue(check_pairs(q, IDENTITY, "wxyz")["passed"])
        bad = check_pairs(q, q, "wxyz")
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["max_angle_deg"], 180)

    def test_nontrivial_rotation_and_opposite_sign(self):
        source = [[0.8, 0.36, 0, 0.48]]
        loaded = [[0.36, 0, 0.48, 0.8]]
        self.assertTrue(check_pairs(source, loaded, "wxyz")["passed"])
        self.assertTrue(check_pairs(loaded, -np.asarray(loaded), "xyzw")["passed"])
        self.assertFalse(check_pairs(loaded, loaded, "wxyz")["passed"])

    def test_invalid_rotations(self):
        for bad in ([], [1, 0, 0, 0], [[0, 0, 0]], [[0, 0, 0, 2]], [[0, 0, 0, 0]],
                    [[np.nan, 0, 0, 1]], [[0, np.inf, 0, 1]], IDENTITY * 2):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    check_pairs(IDENTITY, bad, "xyzw")
                with self.assertRaises(ValueError):
                    check_pairs(bad, IDENTITY, "xyzw")

    def test_agreeing_observations_can_still_be_upside_down(self):
        data = walk_frame()
        self.assertTrue(check_walk(data)["passed"])
        data["root_q"] = [[1, 0, 0, 0]]
        for field in ("obs", "target"):
            data[field][0, 62] = -1
        result = check_walk(data)
        self.assertFalse(result["passed"])
        self.assertEqual(result["upright"], 0)
        self.assertEqual(result["max_abs_error"]["expert_basis"], 0)

    def test_reject_wrong_reference_or_foot(self):
        data = walk_frame()
        data["target"][0, 62] = -1
        self.assertFalse(check_walk(data)["passed"])
        data = walk_frame()
        data["body_delta"][0, 3, 2] = data["obs"][0, -1] = 0.1
        self.assertFalse(check_walk(data)["passed"])
        data["obs"] = data["obs"][:, :-1]
        with self.assertRaises(ValueError):
            check_walk(data)

    def test_archive_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.npz"
            with contextlib.redirect_stdout(io.StringIO()) as out:
                np.savez(path, **walk_frame())
                self.assertEqual(main(["walk", str(path)]), 0)
                self.assertEqual(json.loads(out.getvalue())["upright"], 1)
                args = ["pairs", str(path), "--source-order", "wxyz"]
                np.savez(path, source_q=[[1, 0, 0, 0]], root_q=IDENTITY)
                self.assertEqual(main(args), 0)
                np.savez(path, source_q=IDENTITY, root_q=IDENTITY)
                self.assertEqual(main(args), 1)
                np.savez(path, source_q=IDENTITY)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(args), 2)
