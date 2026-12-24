"""Independent reference comparisons and fault injection for scalar probes."""

from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
import json
from pathlib import Path
import random
import struct
import tempfile
import unittest

from check_rsqrt import _rn, audit, main, oracle


def _value(word):
    return Fraction.from_float(struct.unpack(">f", struct.pack(">I", word))[0])


def _certify(test, value, observed, square):
    # Independent midpoint proof using neighboring values decoded by struct.
    word = int(observed, 16)
    center = _value(word)
    low = (_value(word - 1) + center) / 2
    high = (_value(word + 1) + center) / 2
    if square:
        low, high = low**2, high**2
    test.assertTrue(low < value < high or (word % 2 == 0 and value in (low, high)))


class Binary32OracleTests(unittest.TestCase):
    def test_exact_powers(self):
        self.assertEqual(oracle("40800000"),
                         {"root_rn": "40000000", "direct": "3f000000", "staged": "3f000000"})

    def test_two_valid_rounding_orders(self):
        result = oracle("40e00000")  # seven
        self.assertEqual((result["direct"], result["staged"]), ("3ec1848f", "3ec18490"))

    def test_oracle_against_exact_midpoints(self):
        rng = random.Random(29)
        words = [0x00800000, 0x7f7fffff, 0x3f800000, 0x3f7fffff]
        words.extend((exp << 23) | rng.getrandbits(23) for exp in range(1, 255))
        for word in words:
            with self.subTest(word=word):
                x = _value(word)
                ref = oracle(f"{word:08x}")
                _certify(self, x, ref["root_rn"], True)
                _certify(self, 1 / x, ref["direct"], True)
                _certify(self, 1 / _value(int(ref["root_rn"], 16)), ref["staged"], False)

    def test_midpoint_even_and_power_carry(self):
        for word in [0x3f800000, 0x3f800001, 0x3fffffff]:
            mid = (_value(word) + _value(word + 1)) / 2
            expected = word + word % 2
            self.assertEqual(_rn(mid), expected)
            self.assertEqual(_rn(mid**2, root=True), expected)

    def test_out_of_scope_inputs(self):
        for value in ("00000000", "007fffff", "80000000", "bf800000", "7f800000", "7fc00000", "abcdefg"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                oracle(value)


class ProbeTests(unittest.TestCase):
    inputs = "id,s\n0,40e00000\n1,3f800000\n"
    device = "id,expr,root_rn,split_rn\n0,3ec1848f,402953fd,3ec18490\n1,3f800000,3f800000,3f800000\n"

    def test_expression_contracts(self):
        for mode, count in [(None, 0), ("either", 0), ("direct", 0), ("staged", 1)]:
            result = audit(StringIO(self.inputs), StringIO(self.device), mode)
            self.assertEqual(result["failed_rows"], count)
            self.assertEqual(result["expression_classes"]["direct_only"], 1)

    def test_wrong_root_and_wrong_split(self):
        damaged = self.device.replace("402953fd", "402953fc").replace("3ec18490", "3ec1848f")
        report = audit(StringIO(self.inputs), StringIO(damaged))
        self.assertEqual(report["control_mismatches"], {"root_rn": 1, "split_rn": 1})
        self.assertEqual(report["failed_rows"], 1)

    def test_neither_requires_explicit_gate(self):
        bad = self.device.replace("3ec1848f", "3ec1848e")
        self.assertEqual(audit(StringIO(self.inputs), StringIO(bad))["failed_rows"], 0)
        report = audit(StringIO(self.inputs), StringIO(bad), "either")
        self.assertEqual(report["failed_rows"], 1)
        self.assertEqual(report["expression_classes"]["neither"], 1)

    def test_short_or_unaligned_file(self):
        for rows in ("id,expr\n", "id,expr\n0,3ec1848f\n", self.device.replace("1,", "2,"),
                     self.device.replace("expr", "id")):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit(StringIO(self.inputs), StringIO(rows))

    def test_cli_failure(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "cases.csv", Path(root) / "probe.csv"
            a.write_text(self.inputs)
            b.write_text(self.device)
            with redirect_stdout(StringIO()) as capture:
                self.assertEqual(main([str(a), str(b), "--require-expression", "staged"]), 1)
            self.assertEqual(json.loads(capture.getvalue())["examples"][0]["id"], "0")
