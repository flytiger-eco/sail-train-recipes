#!/usr/bin/env python3
"""retarget_cuda13.py: retarget local wheel CUDA ELF dependencies for the PPU SDK."""
import argparse
import hashlib
import json
from pathlib import Path

# Equal-length SONAME substitutions do not establish CUDA ABI compatibility.
REPLACEMENTS = {
    b"libcudart.so.12": b"libcudart.so.13",
    b"libcublas.so.12": b"libcublas.so.13",
    b"libcublasLt.so.12": b"libcublasLt.so.13",
    b"libcufft.so.11": b"libcufft.so.12",
    b"libnvjpeg.so.12": b"libnvjpeg.so.13",
    b"libnvrtc.so.12": b"libnvrtc.so.13",
    b"libcupti.so.12": b"libcupti.so.13",
    b"libcusolver.so.11": b"libcusolver.so.12",
    # libcudnn.so.8, libcurand.so.10, libcusparse.so.12 and libcuda.so.1 stay unchanged.
}

def retarget(data):
    if data[:6] != b"\x7fELF\x02\x01":
        raise RuntimeError("Only ELF64 little-endian libraries are supported")
    counts = {}
    for old, new in REPLACEMENTS.items():
        if len(old) != len(new):
            raise RuntimeError("SONAME substitutions must preserve byte length")
        counts[old.decode()] = data.count(old)
        data = data.replace(old, new)
    return data, {k: v for k, v in counts.items() if v}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libdir", type=Path, help="Fresh local wheel library directory")
    parser.add_argument("--output", required=True, type=Path, help="New audit file outside the image drivers")
    args = parser.parse_args()
    if not args.libdir.is_dir() or args.libdir.resolve() != args.libdir.absolute():
        raise RuntimeError("Use an existing real directory, not a symlink path")
    plans = []
    for path in sorted(args.libdir.glob("*.so")):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("Refusing symlink or non-file library targets")
        raw = path.read_bytes()
        data, counts = retarget(raw)
        plans.append((path, raw, data, counts))
    if not plans:
        raise RuntimeError("No .so libraries found; refusing an empty success report")
    report = {}
    # Reserve the audit before mutation; an existing report blocks all writes.
    with args.output.open("x", encoding="utf-8") as out:
        for path, raw, data, counts in plans:
            if counts:
                if path.read_bytes() != raw:
                    raise RuntimeError("Library changed concurrently; refusing to overwrite it")
                path.write_bytes(data)
                report[path.name] = {"sha256_before": hashlib.sha256(raw).hexdigest(),
                                     "sha256_after": hashlib.sha256(data).hexdigest(),
                                     "replacements": counts}
        json.dump({"replacements": {k: v["replacements"] for k, v in report.items()},
                   "files": report}, out, indent=2)
        out.write("\n")
    print("report:", args.output)


if __name__ == "__main__":
    main()
