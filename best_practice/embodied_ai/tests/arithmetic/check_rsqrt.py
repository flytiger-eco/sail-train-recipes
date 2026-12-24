"""Audit positive normal binary32 inverse square roots in recorded scalar probes."""

import argparse
import csv
from fractions import Fraction
from itertools import zip_longest
import json
from math import isqrt
from pathlib import Path
import re


def _word(text):
    if not re.fullmatch("[a-fA-F0-9]{8}", text):
        raise ValueError("expected eight hexadecimal digits")
    value = int(text, 16)
    if not 0x00800000 <= value <= 0x7f7fffff:
        raise ValueError("expected positive normal binary32")
    return value


def _exact(word):
    exponent, mantissa = divmod(word, 1 << 23)
    return Fraction((1 << 23) + mantissa) * Fraction(2) ** (exponent - 150)


def _rn(x, root=False):
    """Round x or its square root, using only integer comparisons."""
    if x <= 0:
        raise ValueError("expected positive rational")
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** exponent:
        exponent -= 1
    if root:
        exponent //= 2
    if not -126 <= exponent <= 127:
        raise ValueError("outside normal range")
    # In units of one binade spacing, compare exactly to the half-step.
    power = 2 if root else 1
    scaled = x * Fraction(2) ** ((23 - exponent) * power)
    n, d = scaled.numerator, scaled.denominator
    lower = isqrt(n // d) if root else n // d
    side = (n << power) - d * (2 * lower + 1) ** power
    up = side > 0 or (side == 0 and lower % 2 == 1)
    # Adding the full significand here also carries across a power of two.
    word = ((exponent + 126) << 23) + lower + int(up)
    if word >= 0x7f800000:
        raise ValueError("rounded result overflow")
    return word


def oracle(s):
    x = _exact(_word(s))
    root = _rn(x, root=True)
    return {"root_rn": f"{root:08x}", "direct": f"{_rn(1 / x, root=True):08x}",
            "staged": f"{_rn(1 / _exact(root)):08x}"}


def _reader(stream, required):
    rows = csv.DictReader(stream, strict=True)
    header = rows.fieldnames or []
    if len(set(header)) != len(header) or not set(required).issubset(header):
        raise ValueError(f"expected unique columns including {required}")
    return rows


def audit(cases, observed, require_expression=None):
    inputs = _reader(cases, ("id", "s"))
    outputs = _reader(observed, ("id", "expr"))
    checks = {"root_rn": "root_rn", "split_rn": "staged"}
    counts = {field: 0 for field in checks if field in outputs.fieldnames}
    classes = dict(both=0, direct_only=0, staged_only=0, neither=0)
    failures, examples, ids = 0, [], set()
    for left, right in zip_longest(inputs, outputs):
        if left is None or right is None:
            raise ValueError("incomplete probe")
        if any(None in row or None in row.values() for row in (left, right)):
            raise ValueError("malformed CSV row")
        key = left["id"]
        if not key or key != right["id"] or key in ids:
            raise ValueError("mismatched or duplicate ID")
        ids.add(key)
        ref = oracle(left["s"])
        actual = f"{_word(right['expr']):08x}"
        direct = actual == ref["direct"]
        staged = actual == ref["staged"]
        kind = ("both" if direct and staged else "direct_only" if direct else
                "staged_only" if staged else "neither")
        classes[kind] += 1
        bad = {}
        for field in counts:
            value = f"{_word(right[field]):08x}"
            if value != ref[checks[field]]:
                counts[field] += 1
                bad[field] = value
        accepted = {None: True, "either": direct or staged, "direct": direct, "staged": staged}
        if not accepted[require_expression]:
            bad["expr"] = actual
        if bad:
            failures += 1
            if len(examples) < 5:
                examples.append(dict(id=key, s=left["s"], actual=bad, reference=ref))
    if not ids:
        raise ValueError("empty probe")
    return dict(rows=len(ids), expression_classes=classes, required_expression=require_expression,
                control_mismatches=counts, failed_rows=failures, examples=examples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument("--require-expression", choices=("direct", "staged", "either"))
    args = parser.parse_args(argv)
    try:
        with args.cases.open(newline="") as cases, args.observed.open(newline="") as observed:
            report = audit(cases, observed, args.require_expression)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return int(report["failed_rows"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
