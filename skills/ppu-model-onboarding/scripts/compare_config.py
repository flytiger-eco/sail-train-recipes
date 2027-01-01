"""Compare two local JSON objects, including custom fields and ordered layers."""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys


def unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def reject_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def parse_config(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys,
                         parse_float=Decimal, parse_constant=reject_constant)
    except InvalidOperation as error:
        raise ValueError("invalid decimal") from error
    if not isinstance(obj, dict) or not obj:
        raise ValueError("expected a nonempty JSON object")
    return obj


def read_config(path):
    return parse_config(path.read_text(encoding="utf-8"))


def compare(expected, actual, path):
    # Keep keys and indices separate, even for names containing dots or slashes.
    if type(expected) is not type(actual):
        yield dict(path=path, reason="type")
    elif isinstance(expected, dict):
        for key in sorted(expected.keys() | actual.keys()):
            if key not in actual:
                yield dict(path=path + [key], reason="missing")
            elif key not in expected:
                yield dict(path=path + [key], reason="extra")
            else:
                yield from compare(expected[key], actual[key], path + [key])
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            yield dict(path=path, reason="length", expected=len(expected), actual=len(actual))
        for i, (left, right) in enumerate(zip(expected, actual)):
            yield from compare(left, right, path + [i])
    elif expected != actual:
        yield dict(path=path, reason="value")


def locate(config, names):
    """Show all exact key paths. Never flatten a composite model or guess a section."""
    paths = {key: [] for key in names}

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in paths:
                    paths[key].append(path + [key])
                visit(child, path + [key])
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, path + [i])

    visit(config, [])
    return dict(paths=paths, missing=[k for k, hits in paths.items() if not hits],
                ambiguous=[k for k, hits in paths.items() if len(hits) > 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path, help="reference JSON file")
    parser.add_argument("actual", type=Path, nargs="?", help="candidate JSON file")
    parser.add_argument("--locate", nargs="+", metavar="KEY", help="find field paths in one config")
    args = parser.parse_args()
    if bool(args.actual) == bool(args.locate):
        parser.error("supply a candidate JSON file or --locate with field names")
    try:
        expected = read_config(args.expected)
        if args.locate:
            report = locate(expected, args.locate)
            print(json.dumps(report))
            return int(bool(report["missing"] or report["ambiguous"]))
        actual = read_config(args.actual)
        differences = list(compare(expected, actual, []))
    except (OSError, ValueError, RecursionError) as error:
        print(f"Cannot compare configs: {error}", file=sys.stderr)
        return 2
    # Report paths only. Config values can contain private deployment details.
    print(json.dumps(dict(differences=differences)))
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
