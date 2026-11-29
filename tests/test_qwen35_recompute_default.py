"""Recompute default of the 122B tuning script must follow the sequence length.

A manual 122B 8192-seq run that only calls tune_122b_fsdp.sh OOMs in iteration
0's first forward (141.1 GiB allocated, 768 MiB request failed): the script
defaulted RECOMPUTE_MODE to none, while the CI 8k cell passes full explicitly
and peaks at 66.6 GiB. The default now derives from SEQ_LEN, so the shape that
fits does not depend on copying CI's environment by hand.

The dry-run checks execute the script without torchrun; the argv printed by
run_exp is the same one a cluster node would get.
"""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "best_practice" / "qwen3.5" / "tune_122b_fsdp.sh"


def dry_run(seq_len, recompute=None):
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ.copy()
        for key in (
            "CP",
            "SEQ_LEN",
            "RECOMPUTE",
            "RECOMPUTE_MODE",
            "RECOMPUTE_MODULES",
            "TUNE_DRY_RUN",
            "EXTRA_ARGS",
        ):
            env.pop(key, None)
        env.update({"TUNE_DRY_RUN": "1", "OUTPUT_DIR": tmp, "SEQ_LEN": str(seq_len)})
        if recompute is not None:
            env["RECOMPUTE_MODE"] = recompute
        completed = subprocess.run(
            ["bash", str(SCRIPT)],
            env=env,
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
        )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr)
    line = next(
        line
        for line in completed.stdout.splitlines()
        if line.startswith("TUNE_DRY_RUN_CMD:")
    )
    return shlex.split(line.split(":", 1)[1])


class RecomputeDefaultTests(unittest.TestCase):
    def test_8k_defaults_to_full_recompute(self):
        argv = dry_run(8192)
        self.assertEqual(argv[argv.index("--recompute-granularity") + 1], "full")
        self.assertIn("--recompute-method", argv)
        self.assertIn("--recompute-num-layers", argv)

    def test_shorter_sequences_keep_recompute_off(self):
        for length in (4096, 8191):
            with self.subTest(length=length):
                self.assertNotIn("--recompute-granularity", dry_run(length))

    def test_explicit_mode_is_not_overridden(self):
        argv = dry_run(8192, "selective")
        self.assertEqual(argv[argv.index("--recompute-granularity") + 1], "selective")
        self.assertIn("--recompute-modules", argv)
        self.assertNotIn("--recompute-num-layers", argv)


if __name__ == "__main__":
    unittest.main()
