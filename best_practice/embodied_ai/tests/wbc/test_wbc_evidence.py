"""Synthetic logged evidence for the offline WBC auditor."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from check_wbc import check_run, main


class RunEvidence(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        network = {"matrices": 2, "changed": 1, "max": 0.002}
        self.audit = dict(
            task="GEAR-SONIC", normal_shutdown=True, updates=2, checkpoint_from=5,
            checkpoint_to=7, weights=dict(policy=network, value=network),
            pool=5, matched=4, unpaired=1, distinct_loaded=3,
            loads=[dict(rows=4, unique=3, missing=0)], episode_start_draws=3,
            distinct_drawn=2, bins=[8, 6], sampling_restored=False, kit_error_lines=1,
        )
        self.compare = {
            "from": 5, "to": 7, "policy_state_dict": network, "value_state_dict": network,
            "sampling_bins": [
                [["adp_samp_num_episodes", [n]], ["adp_samp_num_failures", [n]]] for n in (8, 6)
            ],
        }
        self.write("audit.json", self.audit)
        self.write("compare.json", self.compare)
        self.write("training-end.json", dict(global_step=7, normal_shutdown_complete=True))
        self.write("loads.jsonl", dict(ids=[0, 1, 1, 2], unmatched=0))
        self.write("draws.jsonl", [0], "train_start", [1, 2], [1])
        (self.run_dir / "rc").write_text("0\n")
        self.updates = self.run_dir / "updates.csv"
        self.updates.write_text(
            "step,steps_s,seconds,reward,entropy,episode_length,body_error,anchor_error\n"
            "6,10,2,0,1,1,0.1,0.2\n7,20,1,3,2,4,0.2,0.3\n"
        )

    def write(self, name, *records):
        (self.run_dir / name).write_text("".join(json.dumps(x) + "\n" for x in records))

    def test_repeats_and_initialization_excluded_from_coverage(self):
        result = check_run(self.run_dir, 2)
        self.assertEqual(result["distinct_sampled"], 2)
        self.assertEqual(result["percent_of_index"], 40)
        self.assertFalse(result["sampler_restored"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([str(self.run_dir), "--require-all-paired"]), 1)
        with self.assertRaises(ValueError):
            check_run(self.run_dir, 3)

    def test_no_marker_duplicate_marker_and_bad_ids(self):
        for rows in (([1, 2, 1],), ("train_start", "train_start", [1, 2, 1]),
                     ("train_start", [3, 1, 1]), ("train_start", [-1, 1, 1]),
                     ("train_start", [5, 1, 1]), ("train_start", [True, 2, 1])):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.write("draws.jsonl", *rows)
                check_run(self.run_dir)

    def test_incorrect_inventory_or_coverage(self):
        for field, value in (("matched", 5), ("distinct_drawn", 3), ("distinct_loaded", 4),
                             ("episode_start_draws", 4), ("sampling_restored", True)):
            self.write("audit.json", {**self.audit, field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_run(self.run_dir)

    def test_incomplete_shutdown_even_with_zero_exit(self):
        self.write("training-end.json", dict(global_step=7, normal_shutdown_complete=False))
        with self.assertRaises(ValueError):
            check_run(self.run_dir)

    def test_broken_update_trace(self):
        text = self.updates.read_text()
        for bad in (text.replace("7,", "6,"), text.replace("0.2", "nan"), text.split("7,")[0]):
            self.updates.write_text(bad)
            with self.assertRaises(ValueError):
                check_run(self.run_dir)

    def test_unchanged_policy(self):
        self.compare["policy_state_dict"] = dict(matrices=2, changed=0, max=0)
        self.audit["weights"]["policy"] = self.compare["policy_state_dict"]
        self.write("audit.json", self.audit)
        self.write("compare.json", self.compare)
        with self.assertRaises(ValueError):
            check_run(self.run_dir)
