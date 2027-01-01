"""Check local HF config, default safetensors and selected auxiliary files offline."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from inspect_checkpoint import read_object


def metadata(path):
    with path.open("rb") as stream:
        return read_object(stream, path.stat().st_size, index=True)


def relative_parts(name):
    parts = name.split("/")
    if (not name or any(part in ("", ".", "..") for part in parts)
            or "\\" in name or ":" in name or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in name)):
        return None
    return parts


def expected_files(info, model, revision):
    if (not re.fullmatch("[0-9a-f]{40}", revision) or info.get("sha") != revision
            or info.get("id") != model or not model.strip()):
        raise ValueError("metadata must match the requested model and full commit")
    entries = info.get("siblings")
    if not isinstance(entries, list):
        raise ValueError("need trusted Hub model metadata with file details")
    files = {}
    for entry in entries:
        name = entry.get("rfilename") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name or name in files:
            raise ValueError("missing or duplicate filename in Hub metadata")
        if relative_parts(name) is None:
            raise ValueError("expected relative filenames in Hub metadata")
        files[name] = entry
    return files


def digest_spec(name, entry, allow_empty=False):
    size = entry.get("size")
    if type(size) is not int or size < 0 or (size == 0 and not allow_empty):
        raise ValueError(f"missing size for {name}, request metadata with blobs=true")
    if "lfs" in entry:
        lfs = entry["lfs"]
        if (not isinstance(lfs, dict) or type(lfs.get("size")) is not int or lfs["size"] != size
                or not re.fullmatch("[0-9a-f]{64}", str(lfs.get("sha256", "")))):
            raise ValueError(f"invalid LFS metadata for {name}")
        return size, hashlib.sha256(), lfs["sha256"]
    if name.endswith(".safetensors") or not re.fullmatch("[0-9a-f]{40}", str(entry.get("blobId", ""))):
        raise ValueError(f"missing digest for {name}, request metadata with blobs=true")
    # Git identifies ordinary files by their blob object, including the header.
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode("ascii"))
    return size, digest, entry["blobId"]


def check_file(folder, name, files, allow_empty=False):
    if name not in files:
        raise ValueError(f"no trusted metadata for {name}")
    size, digest, expected = digest_spec(name, files[name], allow_empty=allow_empty)
    path = folder / name
    if not path.is_file():
        return "missing"
    before = path.stat()
    if before.st_size != size:
        return "size"
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        return "changed during read"
    return None if digest.hexdigest() == expected else "digest"


def verify(folder, info, model, revision, include=()):
    files = expected_files(info, model, revision)
    discrepancies = {}
    checked = []

    def check(name, allow_empty=False):
        reason = check_file(folder, name, files, allow_empty=allow_empty)
        if reason:
            discrepancies[name] = reason
        else:
            checked.append(name)

    for name in sorted(set(include)):
        parts = relative_parts(name)
        if parts is None:
            raise ValueError("expected a relative Hub filename for --include")
        if name in ("config.json", "model.safetensors.index.json") or name.endswith(".safetensors"):
            raise ValueError("--include is for auxiliary files only")
        # HF caches use links to individual blobs. Reject directory links.
        parent = folder
        for part in parts[:-1]:
            parent /= part
            if parent.is_symlink():
                raise ValueError("unexpected directory link in --include")
        check(name, allow_empty=True)
    check("config.json")
    index = "model.safetensors.index.json"
    if index in files:
        if (folder / "model.safetensors").exists():
            discrepancies["model.safetensors"] = "ambiguous single file alongside the index"
        check(index)
        # Never follow file names from an unverified index.
        if index not in discrepancies:
            mapping = metadata(folder / index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("invalid safetensors index")
            for name in mapping.values():
                if (not isinstance(name, str) or not name.endswith(".safetensors")
                        or any(c in name for c in ("/", "\\", ":"))):
                    raise ValueError("expected shard basenames alongside the index")
            for name in sorted(set(mapping.values())):
                check(name)
    else:
        if (folder / index).exists():
            discrepancies[index] = "unexpected index could redirect loading"
        check("model.safetensors")
    scope = "config_and_default_safetensors" + ("_and_selected_files" if include else "")
    return dict(scope=scope, model=model, revision=revision,
                verified=checked, discrepancies=discrepancies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--metadata", type=Path, required=True, help="trusted Hub response with blobs=true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="full commit ID")
    parser.add_argument("--include", action="append", default=[], metavar="FILE",
                        help="also check a relative auxiliary file, repeat for each input")
    args = parser.parse_args()
    try:
        report = verify(args.snapshot, metadata(args.metadata), args.model, args.revision, args.include)
    except (OSError, ValueError, RecursionError) as error:
        print(f"Cannot verify snapshot: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report))
    return int(bool(report["discrepancies"]))


if __name__ == "__main__":
    sys.exit(main())
