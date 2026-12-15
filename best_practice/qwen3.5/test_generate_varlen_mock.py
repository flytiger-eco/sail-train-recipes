"""Run in the recipe image with python -m unittest test_generate_varlen_mock."""

import contextlib
import io
import unittest

from generate_varlen_mock import make_plan, parse_args


def settings(dp, length, *extra):
    return parse_args([
        "--model-size", "2b", "--output-dir", "unused-mock-output",
        "--dp", str(dp), "--seq-length", str(length), *extra,
    ])


class MixedCPTest(unittest.TestCase):
    def test_reference_schedules(self):
        cases = {
            (8, 32768): [2, 3, 1, 4, 2, 3],
            (16, 32768): [2, 3, 2, 3, 2, 3],
            (8, 16384): [1, 2, 1, 2, 1, 2],
            (16, 16384): [1, 2, 1, 2, 1, 2],
        }
        for (dp, length), mixed in cases.items():
            with self.subTest(dp=dp, length=length):
                plan, lengths = make_plan(settings(dp, length))
                self.assertEqual([row["mixed"] for row in plan], [[i] for i in mixed])
                self.assertEqual(max(lengths[i] for row in plan for i in row["ids"]), length)
                for row in plan:
                    self.assertEqual(len(row["ids"]), dp * 12 * 2)
                    self.assertEqual(row["tokens"], sum(lengths[i] for i in row["ids"]))
                    sizes = row["plan"][row["mixed"][0] - 1]
                    self.assertEqual(set(sizes), {1, 2, 4} if length == 32768 else {1, 2})

    def test_custom_batch(self):
        args = settings(8, 16384, "--mbs", "8", "--ga", "2", "--train-iters", "3", "--seed", "42")
        plan, _ = make_plan(args)
        self.assertEqual(len(plan), 3)
        self.assertEqual(plan, make_plan(args)[0])
        for row in plan:
            self.assertTrue(row["mixed"])
            self.assertEqual(len(row["ids"]), 128)

    def test_impossible_topology(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            settings(4, 32768)
