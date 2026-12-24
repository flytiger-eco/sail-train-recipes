"""CPU controls for the recorded-system scorer. No backend is required."""
import csv
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import solver_precision as sp
else:
    import solver_precision as sp


def example():
    # Hand-computed solutions for two symmetric positive definite systems.
    x = np.array([[2, -1], [1, 3]], dtype=np.float32)
    return dict(matrix=np.array([[[4., 1.], [1., 3.]], [[2., -1.], [-1., 2.]]]),
                rhs=np.array([[7., -1.], [-1., 5.]]), dense=x, sparse=x.copy())


def packed_example():
    data = example()
    data["matrix"] = data["matrix"][:, [0, 1, 1], [0, 0, 1]]
    return dict(**data, M_rownnz=np.array([1, 2]), M_colind=np.array([0, 0, 1]))


class SolverPrecisionTests(unittest.TestCase):
    def test_packed_and_full(self):
        report = sp.replay(example())
        self.assertEqual(report, sp.replay(packed_example()))
        self.assertFalse(sp.violations(report, 1e-12))

    def test_batched_articulated_size(self):
        rng = np.random.default_rng(101)
        lower = np.tril(rng.normal(0, 0.05, (12, 43, 43))) + np.eye(43)
        matrix = lower @ lower.swapaxes(-1, -2)
        x = rng.normal(size=(12, 43))
        rhs = (matrix @ x[..., None])[..., 0]
        report = sp.replay(dict(matrix=matrix, dense=x, sparse=x.astype("f4"), rhs=rhs))
        self.assertLess(report["methods"]["dense"][sp.SOLUTION], 1e-12)
        self.assertGreater(report["methods"]["sparse"][sp.SOLUTION], 0.)
        self.assertFalse(sp.violations(report, 1e-6))

    def test_one_bad_world(self):
        data = example()
        data["sparse"][1, 1] += 1
        result = sp.replay(data)
        stats = result["methods"]["sparse"]
        self.assertEqual(stats["worst_solution_index"], 1)
        self.assertAlmostEqual(stats[sp.SOLUTION], 1 / np.sqrt(10))
        self.assertAlmostEqual(stats[sp.RESIDUAL], np.sqrt(5 / 26))
        self.assertEqual(stats[sp.ABSOLUTE], 1)
        self.assertEqual(len(sp.violations(result, 1e-3)), 3)

    def test_agreement_is_insufficient(self):
        data = example()
        data["rhs"] = data["rhs"][::-1]
        result = sp.replay(data)
        self.assertEqual(result["methods"]["sparse"][sp.GAP], 0.)
        self.assertEqual(len(sp.violations(result, 1e-3)), 4)

    def test_zero_rhs(self):
        data = example()
        for k in ("rhs", "sparse", "dense"):
            data[k][:] = 0
        self.assertFalse(sp.violations(sp.replay(data), 0))
        data["sparse"][0, 0] = 1
        self.assertTrue(sp.violations(sp.replay(data), 1))

    def test_reject_malformed_packing(self):
        for key, indices in (("M_rownnz", [2, 2]), ("M_colind", [0, 0, 0]),
                             ("M_colind", [1, 0, 1]), ("M_colind", [0, -1, 1])):
            with self.subTest(key=key, indices=indices):
                data = packed_example()
                data[key] = indices
                with self.assertRaises(ValueError):
                    sp.replay(data)

    def test_reject_bad_systems(self):
        for field, index, value in (("matrix", (0, 0, 1), 3), ("matrix", (1, 0, 0), -1),
                                    ("sparse", (0, 1), np.nan), ("rhs", (0, 0), np.inf)):
            data = example()
            data[field][index] = value
            with self.assertRaises((ValueError, np.linalg.LinAlgError)):
                sp.replay(data)
        data = example()
        data["dense"] = data["dense"][:1]
        with self.assertRaises(ValueError):
            sp.replay(data)

    def test_archive_controls(self):
        header = ["step", "system", "method", "median_ms", sp.MEDIAN, sp.P99,
                  sp.SOLUTION, sp.RESIDUAL, sp.GAP, sp.ABSOLUTE]
        rows = [[i, system, method, 1, 0, 0, 0, 0, 0, 0] for i in (2, 20)
                for system in ("implicit", "inertia") for method in ("dense", "sparse")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.csv"

            def read(records):
                with path.open("w", newline="") as out:
                    csv.writer(out).writerows([header] + records)
                return sp.archive(path)

            self.assertEqual(read(rows)["mode"], "summary_only")
            for records in (rows[:-1], rows + rows[:1], rows[1:] + [rows[0][:5] + [1, 0, 0, 0, 0]],
                            rows[1:] + [rows[0][:-1] + [np.nan]]):
                with self.assertRaises(ValueError):
                    read(records)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "systems.npz"
            data = packed_example()
            for code, delta in ((0, 0), (1, 1), (2, np.nan)):
                data["sparse"][0, 0] = 2 + delta
                np.savez(path, **data)
                with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                    self.assertEqual(sp.main([str(path), "--limit", "1e-6"]), code)
                if code != 2:
                    self.assertEqual(json.loads(out.getvalue())["mode"], "matrix_replay")


if __name__ == "__main__":
    unittest.main()
