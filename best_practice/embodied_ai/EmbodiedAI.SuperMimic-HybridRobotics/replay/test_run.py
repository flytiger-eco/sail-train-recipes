"""Offline checks of the opt-in launcher. No simulator or accelerator is used."""

import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class TestInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = argparse.Namespace(
            command="check",
            motion="stand",
            clip=run.HERE.parent / "assets" / "stand_motion.npz",
            out=self.root / "new",
            seed=43,
            compile=False,
        )

    def test_paired_policy_inputs(self):
        def emit(tag, goal):
            records = [
                dict(seed=seed, context={}, initial="a", policy_inputs=dict(history="b", goal_motion=goal))
                for seed in [42, 1337, 2026]
            ]
            (self.root / f"held-{tag}.log").write_text(
                "".join("COMPLETE " + json.dumps(row) + "\n" for row in records)
            )

        emit("candidate", "c")
        emit("baseline", "c")
        self.assertEqual(run.matched_inputs(self.root, "held"), ["goal_motion", "history"])
        emit("baseline", "d")
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            run.matched_inputs(self.root, "held")

    def emit_traces(self, flip=False, invalid=False):
        import numpy as np

        for seed in (42, 1337, 2026):
            for tag in ("candidate", "baseline"):
                outcome = np.zeros(64, dtype=bool)
                outcome[int(flip and tag == "baseline")] = True
                steps = np.where(outcome, 498, 1)
                xyz = np.zeros((498, 64, 2, 3), dtype=np.float32)
                if tag == "candidate":
                    xyz[1:, 2] = 1  # This slot has already reset.
                    if invalid:
                        xyz[0, 2] = np.nan
                np.savez(self.root / f"held-{tag}-{seed}.npz", success=outcome, steps=steps, position=xyz)

    def test_post_reset_frames_do_not_count(self):
        self.emit_traces()
        self.assertEqual(run.paired_counts(self.root, "held"), dict(
            starts=192, changed_outcomes=0, changed_stop_steps=0, changed_active_xyz_frames=0))

    def test_equal_totals_can_hide_swapped_outcomes(self):
        self.emit_traces(flip=True)
        result = run.paired_counts(self.root, "held")
        self.assertEqual((result["changed_outcomes"], result["changed_stop_steps"]), (6, 6))

    def test_nonfinite_active_trace(self):
        self.emit_traces(invalid=True)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            run.paired_counts(self.root, "held")

    def test_standing(self):
        self.assertEqual(run.run(self.args)["clip_sha256"], run.CLIPS["seen"]["stand"])
        self.assertFalse(self.args.out.exists())

    def test_wrong_clip(self):
        self.args.motion = "walk"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            run.run(self.args)

    def test_no_held_standing(self):
        self.args.split = "held"
        with self.assertRaisesRegex(ValueError, "no held-out"):
            run.run(self.args)

    def test_incomplete_model(self):
        self.args.command = "record"
        self.args.play = False
        self.args.candidate = self.args.baseline = self.root
        with self.assertRaisesRegex(ValueError, "actor.pt"):
            run.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_no_overwrite(self):
        self.args.command = "train"
        self.args.out.mkdir()
        with self.assertRaises(FileExistsError):
            run.run(self.args)

    def test_failure_preserves_log_without_completion_marker(self):
        self.args.command = "train"
        with (
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1)) as call,
            self.assertRaisesRegex(RuntimeError, "Exit status 1"),
        ):
            run.run(self.args)
        self.assertEqual(call.call_args.kwargs["env"]["TORCHDYNAMO_DISABLE"], "1")
        self.assertIn("1501", call.call_args.args[0])
        self.assertIn("43", call.call_args.args[0])
        self.assertTrue((self.args.out / "train.log").is_file())
        self.assertFalse((self.args.out / "run.json").exists())


if __name__ == "__main__":
    unittest.main()
