"""Stage the released model, three AlpaSim scenes and local processor outside the image."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import processor

LOCK = json.loads(Path(__file__).with_name("assets.json").read_text())


def verify(model, scenes):
    for key, base in (("model", model), ("scenes", scenes)):
        for item in LOCK[key]["files"]:
            relative = Path(item["path"])
            if key == "scenes":
                relative = relative.relative_to("sample_set/26.10_release")
            path = base / relative
            if not path.is_file() or path.stat().st_size != item["size"]:
                raise ValueError(f"Missing or incomplete asset {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Content mismatch for {path}")
        print(f'Verified {key} at {base}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not args.check_only:
        for key, entry in LOCK.items():
            subprocess.run(["hf", "download", entry["repo"], *(f["path"] for f in entry["files"]),
                            "--repo-type", "dataset" if key == "scenes" else "model",
                            "--revision", entry["revision"], "--local-dir", root / key], check=True)
    processor.prepare(root / "processor", download=not args.check_only)
    verify(root / "model", root / "scenes/sample_set/26.10_release")


if __name__ == "__main__":
    main()
