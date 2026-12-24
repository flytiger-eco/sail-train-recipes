"""CPU tests for the offline checks. No simulator or device required."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from check_physx import compare, main


def drop():
    """Two bodies fall for three updates, then reach the floor."""
    data = {"seed": np.array([7])}
    for tag in ("baseline", "candidate"):
        pose = np.zeros((1, 6, 2, 7))
        pose[0, :, 1, 0] = 1
        pose[..., 2] = np.maximum(0, 0.02 - 0.5 * 9.81 * (np.arange(6)[:, None] / 60) ** 2)
        pose[..., 6] = 1
        count = np.zeros((1, 7, 2, 3), dtype=int)
        count[:, 5:, :, 2] = 1
        data[tag + "_counts"] = count
        data[tag + "_pose"] = pose
        data[tag + "_velocity"] = np.zeros((1, 2, 6))
    return data


class PhysXTraceTests(unittest.TestCase):
    def setUp(self):
        self.data = drop()

    def row(self, **kwargs):
        return compare(self.data, **kwargs)["rows"][0]

    def test_free_fall_and_first_contact(self):
        row = self.row(max_mm=0, max_deg=0)
        self.assertFalse(row["failures"])
        self.assertEqual(row["first_updates"], [6, 6])
        self.assertAlmostEqual(row["flight"]["candidate"]["mean_gravity"], 9.81)

    def test_common_gravity_error_is_detected(self):
        for tag in ("baseline", "candidate"):
            self.data[tag + "_pose"][..., 2] *= 0.5
        self.assertEqual(self.row()["failures"], ["baseline_gravity", "candidate_gravity"])

    def test_shared_drift_is_detected(self):
        for tag in ("baseline", "candidate"):
            self.data[tag + "_pose"][0, 1, 0, 0] += 0.001
        self.assertIn("candidate_horizontal_motion", self.row()["failures"])

    def test_reset_velocity(self):
        self.data["candidate_velocity"][0, 1, 2] = 1
        self.assertIn("reset", self.row()["failures"])

    def test_moved_first_contact(self):
        self.data["candidate_counts"][0, 5] = 0
        self.assertIn("first_update", self.row()["failures"])

    def test_first_matrix_mismatch(self):
        self.data["candidate_counts"][0, 5, :, 2] = [0, 2]
        self.assertIn("first_counts", self.row()["failures"])

    def test_missing_contacts_on_both_sides(self):
        for tag in ("baseline", "candidate"):
            self.data[tag + "_counts"].fill(0)
        self.assertIn("missing_contact", self.row()["failures"])

    def test_warmup_contact_precludes_free_fall(self):
        for tag in ("baseline", "candidate"):
            self.data[tag + "_counts"][0, 0, 1, 2] = 1
        self.data["candidate_velocity"][0, 1, 2] = 1
        report = compare(self.data, require_flight=True)
        self.assertEqual(report["flight_controls"], 0)
        self.assertFalse(report["rows"][0]["reset_equal"])
        self.assertEqual(report["failures"], ["no_flight_control"])
        self.assertFalse(report["checks_passed"])

    def test_post_contact_divergence_with_matching_counts(self):
        self.data["candidate_pose"][0, 4, 1, 0] += 0.25
        row = self.row(max_mm=10)
        self.assertIsNone(row["first_count_difference"])
        self.assertEqual((row["peak_frame"], row["peak_body"]), (4, 1))
        self.assertEqual((row["peak_mm"], row["end_mm"]), (250, 0))
        self.assertEqual(row["failures"], ["position"])

    def test_rotation_sign_and_rotation_fault(self):
        q = self.data["candidate_pose"][..., 3:]
        q *= -1
        self.assertEqual(self.row(max_deg=0)["peak_deg"], 0)
        q[0, 5, 0] = [0, 0, 1, 0]
        self.assertIn("orientation", self.row(max_deg=1)["failures"])

    def test_corrupt_trace(self):
        for key, index, value in [
            ("candidate_counts", (0, 5, 0, 1), 1),
            ("candidate_counts", (0, 5, 0, 2), -1),
            ("candidate_pose", (0, 0, 0, 6), 0),
            ("baseline_velocity", (0, 0, 0), np.nan),
        ]:
            with self.subTest(key=key, index=index):
                data = drop()
                data[key][index] = value
                with self.assertRaises(ValueError):
                    compare(data)

    def test_malformed_or_vacuous_request(self):
        for options in ({"max_mm": np.nan}, {"candidate": "baseline"}, {"warmups": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                compare(self.data, **options)

    def test_cli_exit_codes_and_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "drop.npz")
            for delta, code in ((0.0, 0), (0.1, 1)):
                self.data["candidate_pose"][0, -1, 0, 0] = delta
                np.savez(path, **self.data)
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main([path, "--max-mm", "1"]), code)
                self.assertEqual(json.loads(output.getvalue())["checks_passed"], code == 0)
            np.savez(path, seed=np.array([0]))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main([path])
            self.assertEqual(caught.exception.code, 2)
