"""Tiny two-start controls for first-episode replay scoring."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from score_replay import CONTEXT, main, score


class TestReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.options = dict(seeds=[7], starts=2, horizon=4)
        self.errors = np.zeros((4, 2, 3))
        self.record = dict(seed=7, dt=0.02, initial="a" * 64, context={k: "b" * 64 for k in CONTEXT})
        self.write("baseline")
        self.write("candidate")

    def write(self, name, lengths=(4, 4), hits=None, reload_ok=True, pad=True, **extra):
        if hits is None:
            hits = np.array(lengths) == 4
        e = self.errors.copy()
        if pad:
            e[np.arange(4)[:, None] >= lengths] = np.nan
        np.savez(self.root / f"held-{name}-7.npz", errors=e, steps=lengths, success=hits, **extra)
        row = dict(self.record, step=list(lengths), success=int(sum(hits)))
        marker = "STRICT_RELOAD_OK\n" if reload_ok else ""
        (self.root / f"held-{name}.log").write_text(marker + "COMPLETE " + json.dumps(row))

    def run_score(self, **options):
        return score(self.root, "held", **self.options, **options)

    def test_equal_inputs(self):
        r = self.run_score()
        self.assertTrue(r["matched"])
        self.assertEqual(r["both_finish"], 2)
        self.assertEqual(r["common_pre_action_states"], 8)

    def test_unmatched_state(self):
        self.record["initial"] = "d" * 64
        self.write("candidate")
        r = self.run_score()
        self.assertEqual(r["mismatched_fields"], {"7": ["initial"]})
        self.assertNotIn("common_window", r["baseline"])

    def test_unmatched_randomization_or_observation(self):
        for k in CONTEXT:
            with self.subTest(key=k):
                self.record["context"][k] = "e" * 64
                self.write("candidate")
                r = self.run_score()
                self.assertEqual(r["mismatched_fields"], {"7": [k]})
                self.assertEqual(r["failures"], ["unmatched_inputs"])
                self.assertNotIn("both_finish", r)
                self.record["context"][k] = "b" * 64

    def test_early_stop_and_equal_start_weights(self):
        self.write("baseline", lengths=(1, 4))
        self.errors[:, 0, 0] = [2, 100, 100, 100]
        self.errors[:, 1, 0] = [4, 4, 4, 4]
        self.write("candidate")
        r = self.run_score()
        self.assertEqual(r["common_pre_action_states"], 5)
        self.assertEqual(r["only_candidate"], 1)
        self.assertEqual(r["candidate"]["common_window"]["body_m"], 3)
        self.assertEqual(r["candidate"]["own_window"]["body_m"], 39.75)

    def test_drift_despite_success(self):
        self.errors[:, :, 2] = np.arange(4)[:, None]
        self.write("candidate")
        r = self.run_score(max_last_anchor_m=1)
        self.assertEqual(r["both_finish"], 2)
        self.assertEqual(r["candidate"]["last_anchor_mean_m"], 3)
        self.assertEqual(r["failures"], ["candidate_last_anchor_mean"])

    def test_no_survivor_fails_endpoint_check(self):
        self.write("candidate", lengths=(1, 2))
        r = self.run_score(max_last_anchor_m=1)
        self.assertIsNone(r["candidate"]["last_anchor_mean_m"])
        self.assertTrue(r["failures"])

    def test_invalid_padding_or_early_success(self):
        for kwargs in (dict(pad=False), dict(hits=[True, True])):
            self.write("candidate", lengths=(1, 4), **kwargs)
            with self.assertRaises(ValueError):
                self.run_score()

    def test_nan_in_active_state(self):
        self.errors[1, 0, 0] = np.nan
        self.write("candidate")
        with self.assertRaises(ValueError):
            self.run_score()

    def test_missing_reload_or_wrong_dt(self):
        self.write("candidate", reload_ok=False)
        with self.assertRaises(ValueError):
            self.run_score()
        self.record["dt"] = 0.01
        self.write("candidate")
        with self.assertRaises(ValueError):
            self.run_score()

    def test_anchor_position_disagrees(self):
        self.errors[1, 0, 2] = 1
        self.write("candidate", position=np.zeros((4, 2, 2, 3)))
        with self.assertRaises(ValueError):
            self.run_score()

    def test_no_logs_suppresses_paired_results(self):
        (self.root / "held-baseline.log").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_score()
        report = self.run_score(descriptive_only=True)
        self.assertIsNone(report["matched"])
        self.assertNotIn("common_pre_action_states", report)
        self.assertNotIn("common_window", report["candidate"])

    def test_cli_mismatch(self):
        self.record["context"]["foot_friction"] = "f" * 64
        self.write("candidate")
        with redirect_stdout(io.StringIO()) as output:
            code = main([str(self.root), "--split", "held", "--seeds", "7", "--starts", "2", "--horizon", "4"])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(output.getvalue())["matched"])
