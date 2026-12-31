"""Inventory a trusted local safetensors snapshot without loading tensor data."""

import argparse
import collections
import json
import math
from pathlib import Path
import sys


MAX_JSON_BYTES = 100_000_000
# Packed formats can be stored as integer tensors with separate scales.
BITS = {
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
    "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8, "BF16": 16,
    **{f"{kind}{n}": n for kind in ("I", "U") for n in (8, 16, 32, 64)},
    **{f"F{n}": n for n in (16, 32, 64)},
}


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_object(stream, size, *, index=False):
    if not 0 < size <= MAX_JSON_BYTES:
        raise ValueError("invalid index or header size")
    data = stream.read(size)
    if len(data) != size or not (data.lstrip() if index else data).startswith(b"{"):
        raise ValueError("short or invalid JSON object")
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)


def read_shard(path):
    if not path.is_file():
        raise ValueError(f"missing shard {path.name!r}")
    # Avoid buffered read-ahead into the tensor payload on large network files.
    with path.open("rb", buffering=0) as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = read_object(stream, size)
    header.pop("__metadata__", None)
    if not header:
        raise ValueError("empty shard")
    spans = []
    for key, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"invalid tensor descriptor for {key!r}")
        shape, dtype, offsets = (info.get(k) for k in ("shape", "dtype", "data_offsets"))
        if (not isinstance(shape, list) or not isinstance(dtype, str) or not dtype
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in shape + offsets)):
            raise ValueError(f"invalid tensor metadata for {key!r}")
        start, end = offsets
        if end < start or (dtype in BITS and math.prod(shape) * BITS[dtype] != (end - start) * 8):
            raise ValueError(f"inconsistent tensor size for {key!r}")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("overlapping or non-contiguous tensor offsets")
        cursor = end
    if cursor != path.stat().st_size - 8 - size:
        raise ValueError(f"payload length mismatch in {path.name!r}")
    return header, cursor


def inventory(snapshot, include_tensors=False, *, index_only=False):
    if snapshot.is_dir():
        index = snapshot / "model.safetensors.index.json"
        snapshot = index if index_only or index.exists() else snapshot / "model.safetensors"
    groups = collections.defaultdict(set)
    if snapshot.name.endswith(".safetensors.index.json"):
        with snapshot.open("rb") as stream:
            mapping = read_object(stream, snapshot.stat().st_size, index=True).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("missing or empty weight_map")
        for key, name in mapping.items():
            if (not isinstance(name, str) or not name.endswith(".safetensors")
                    or "/" in name or "\\" in name or ":" in name):
                raise ValueError("expected a shard filename in the index directory")
            groups[name].add(key)
        if index_only:
            return dict(scope="index_only", indexed_keys=len(mapping),
                        referenced_shards=sorted(groups),
                        missing_shards=[name for name in sorted(groups)
                                        if not (snapshot.parent / name).is_file()])
    elif index_only:
        raise ValueError("--index-only requires a safetensors index")
    elif snapshot.suffix == ".safetensors":
        groups[snapshot.name] = None
    else:
        raise ValueError("expected a snapshot directory, safetensors index or single shard")

    counts = collections.Counter()
    total = 0
    tensors = {}
    for name, expected in sorted(groups.items()):
        header, size = read_shard(snapshot.parent / name)
        if expected is not None and header.keys() != expected:
            raise ValueError(f"index/header key mismatch in {name!r}")
        total += size
        for key, info in header.items():
            counts[info["dtype"]] += 1
            if include_tensors:
                tensors[key] = dict(shard=name, dtype=info["dtype"], shape=info["shape"])
    report = dict(shards=len(groups), tensor_count=sum(counts.values()),
                  dtype_counts=counts, payload_bytes=total,
                  unchecked_dtypes=sorted(counts.keys() - BITS.keys()))
    if include_tensors:
        report["tensors"] = tensors
    return report


def check_splits(tensors, path):
    """Check planned contiguous splits against the original, unsharded tensor axes."""
    with path.open("rb") as stream:
        plan = read_object(stream, path.stat().st_size, index=True)
    if not plan:
        raise ValueError("empty split plan")
    for name, rule in plan.items():
        if name not in tensors:
            raise ValueError(f"unknown split source {name!r}")
        if not isinstance(rule, dict) or set(rule) != {"axis", "sizes"}:
            raise ValueError(f"expected axis and sizes for {name!r}")
        axis, sizes = rule["axis"], rule["sizes"]
        shape = tensors[name]["shape"]
        if (type(axis) is not int or not -len(shape) <= axis < len(shape)
                or not isinstance(sizes, list) or len(sizes) < 2
                or any(type(n) is not int or n <= 0 for n in sizes)):
            raise ValueError(f"invalid split for {name!r} with shape {shape}")
        if sum(sizes) != shape[axis]:
            raise ValueError(f"{name!r} axis {axis} has width {shape[axis]}, "
                             f"planned sizes {sizes} sum to {sum(sizes)}")
    return len(plan)


def source_coverage(tensors, path):
    """Compare source names with a loader trace. Never guess a buffer from its suffix."""
    trace = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(trace, dict) or set(trace) - {"loaded", "regenerated"}:
        raise ValueError("expected loaded names and optional regenerated buffer records")
    loaded = trace.get("loaded")
    buffers = trace.get("regenerated", {})
    if (not isinstance(loaded, list) or not loaded
            or not all(isinstance(k, str) and k for k in loaded)
            or len(set(loaded)) != len(loaded) or not isinstance(buffers, dict)
            or set(loaded).intersection(buffers)):
        raise ValueError("use distinct loaded source names and disjoint regenerated keys")
    invalid = []
    for name, check in buffers.items():
        info = tensors.get(name)
        if (not info or not isinstance(check, dict)
                or not isinstance(check.get("shape"), list)
                or not all(type(n) is int for n in check["shape"])
                or check["shape"] != info["shape"] or check.get("dtype") != info["dtype"]
                or check.get("verified") is not True
                or not isinstance(check.get("evidence"), str) or not check["evidence"].strip()):
            invalid.append(name)
    claimed = set(loaded).union(buffers)
    return dict(loaded=len(loaded), regenerated=len(buffers),
                unaccounted=sorted(tensors.keys() - claimed),
                unknown=sorted(claimed - tensors.keys()), invalid_buffers=sorted(invalid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="directory, index or one .safetensors file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tensors", action="store_true", help="include local names and shapes")
    mode.add_argument("--coverage", type=Path, help="compare against a local loader trace JSON")
    mode.add_argument("--splits", type=Path, help="check planned split widths against source headers")
    mode.add_argument("--index-only", action="store_true",
                      help="list referenced and missing shards without reading shard headers")
    args = parser.parse_args()
    try:
        report = inventory(args.snapshot, args.tensors or bool(args.coverage or args.splits),
                           index_only=args.index_only)
        if args.splits:
            report["checked_splits"] = check_splits(report.pop("tensors"), args.splits)
        if args.coverage:
            report["coverage"] = source_coverage(report.pop("tensors"), args.coverage)
    except (OSError, ValueError, RecursionError) as error:
        print(f"Cannot inventory checkpoint: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    audit = report.get("coverage", {})
    gaps = any(audit.get(key) for key in ("unaccounted", "unknown", "invalid_buffers"))
    return 1 if report.get("missing_shards") or gaps else 0


if __name__ == "__main__":
    sys.exit(main())
