"""Check Python names and flag repeated reference logic without running the files."""

import argparse
import ast
import builtins
import json
from pathlib import Path
import symtable
import sys
import tokenize


IMPLICIT = set(vars(builtins)) | {
    "__file__", "__cached__", "__loader__", "__package__", "__spec__", "__path__",
    "__annotations__", "__class__",
}


def unresolved(path):
    with tokenize.open(path) as source:
        root = symtable.symtable(source.read(), str(path), "exec")
    bound = IMPLICIT | {s.get_name() for s in root.get_symbols()
                        if s.is_assigned() or s.is_imported() or s.is_namespace()}
    stack = [root]
    while stack:
        scope = stack.pop()
        stack.extend(reversed(scope.get_children()))
        missing = sorted(s.get_name() for s in scope.get_symbols()
                         if s.is_referenced() and s.is_global() and s.get_name() not in bound)
        if missing:
            yield dict(file=path.name, scope=scope.get_name(), first_line=scope.get_lineno() or 1,
                       unresolved=missing)


def blocks(path):
    """Index runs of three consecutive statements containing a call or arithmetic."""
    tree = ast.parse(path.read_bytes(), filename=path.name)
    for node in ast.walk(tree):
        for _, body in ast.iter_fields(node):
            if not isinstance(body, list) or len(body) < 3 or not isinstance(body[0], ast.stmt):
                continue
            keys = [ast.dump(s, include_attributes=False) for s in body]
            for i in range(len(body) - 2):
                key = tuple(keys[i:i + 3])
                if any(isinstance(child, (ast.Call, ast.BinOp))
                       for statement in body[i:i + 3] for child in ast.walk(statement)):
                    yield key, body[i].lineno, body[i + 2].end_lineno


def overlaps(path, reference):
    matches = sorted((start, end, reference[key]) for key, start, end in blocks(path)
                     if key in reference)
    last = -1
    for start, end, other in matches:
        if start > last:
            yield dict(file=path.name, lines=[start, end], reference_lines=other)
            last = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="also compare with this separate Python source")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    findings = []
    try:
        if args.reference:
            path = args.reference
            reference = {key: [a, b] for key, a, b in blocks(path)}
        for path in args.files:
            findings.extend(unresolved(path))
            if args.reference:
                findings.extend(overlaps(path, reference))
    except (OSError, SyntaxError, ValueError, RecursionError) as error:
        print(f"Cannot inspect {path.name} at line {getattr(error, 'lineno', None)}: "
              f"{getattr(error, 'msg', type(error).__name__)}", file=sys.stderr)
        return 2
    print(json.dumps({"findings": findings}))
    return int(bool(findings))


if __name__ == "__main__":
    sys.exit(main())
