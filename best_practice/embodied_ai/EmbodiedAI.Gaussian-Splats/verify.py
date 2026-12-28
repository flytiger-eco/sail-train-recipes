"""Run on Linux with NumPy. No rendering devices, Docker or scene assets needed."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import launch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "renderer"))
import ipc


class Checks(unittest.TestCase):
    def test_selection(self):
        status = "0, 0, 0\n1, 8, 0\n2, 4096, 0\n3, 0, 20\n"
        with patch("subprocess.check_output", return_value=status):
            self.assertEqual(launch.idle_cards("1,0"), [1, 0])
            for cards in ("", "2", "3", "4", "1,1", "0,1,2", "-1"):
                with self.assertRaises((RuntimeError, ValueError)):
                    launch.idle_cards(cards)

    def test_historical_results(self):
        with (ROOT / "reports/performance.csv").open() as f:
            results = list(csv.DictReader(f))
        self.assertEqual(len(results), 10)
        for record in results:
            self.assertEqual(int(record["frames"]), 100)
            self.assertAlmostEqual(1000 / float(record["mean_ms"]), float(record["fps"]), places=3)
            self.assertEqual(int(record["geometry_changes"]), 0)
        with (ROOT / "reports/quality.csv").open() as f:
            views = [row for row in csv.DictReader(f) if row["region"] == "full"]
        self.assertEqual(len(views), 5)
        self.assertEqual(sum(float(r["ssim"]) >= 0.95 for r in views), 4)

    def test_row_assembly(self):
        # Send a deterministic signal through the real socket and shared buffers.
        def fake(mode, path, gpu, rank, parts, shared):
            return subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "worker",
                    str(rank),
                    str(parts),
                    str(shared),
                ]
            )

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"MODES": "0,3", "FRAMES": "1"}),
        ):
            batch = Path(d)
            ipc.benchmark([0, 1], batch, fake, lambda ids: None)
            with np.load(batch / "n2/frame3.npz") as out:
                np.testing.assert_array_equal(out["rgb"][:, 0, 0], np.arange(512) % 256)
                self.assertTrue((out["z"] == 1).all())
            checks = json.loads((batch / "n2/check3.json").read_text())
            self.assertEqual(np.asarray(checks).shape, (8, 5, 3))
            self.assertFalse(np.any(checks))


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        rank, parts = map(int, sys.argv[2:4])
        for token, out, stats in ipc.worker(rank, parts, 512, 768, Path(sys.argv[4])):
            rows = slice(rank, None, parts)
            out[0][rows] = np.arange(rank, 512, parts)[:, None, None] % 256
            out[1][rows] = token % 16
            stats[:] = 0
    else:
        unittest.main()
