"""Download and verify pinned PPU/public wheels with multi-source segmented resumption."""

import argparse
import gzip
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

BASE = "https://pkg.flytiger-eco.com/artifactory/pypi_generic"
ARTIFACTS = [
    (
        "torch/2.13.0+v0.1.0.ppu2.2.0/torch-2.13.0+cu130ubuntu2404oe-cp312-cp312-linux_x86_64.whl",
        "torch-2.13.0+v0.1.0.ppu2.2.0-cp312-cp312-linux_x86_64.whl",
        538808328,
        "743b43fa03ed98ce895a490762f19fb49e160d8e179d670bcf1e5b7e19930b0f",
    ),
    (
        "viser/1.0.26+v0.1.0.ppu2.2.0/viser-1.0.26+cu130torch2.13.0ubuntu2404ce-cp312-cp312-linux_x86_64.whl",
        "viser-1.0.26+v0.1.0.ppu2.2.0-cp312-cp312-linux_x86_64.whl",
        2760858,
        "249c9abfd422213f28d182c9450c6dc426c7d15348874d1a82d316fe5a68e999",
    ),
]
CHUNK = 8 * 1024 * 1024
PUBLIC_MIRRORS = {
    "aliyun": "https://mirrors.aliyun.com/pypi",
    "ustc": "https://mirrors.ustc.edu.cn/pypi",
    "tencent": "https://mirrors.cloud.tencent.com/pypi",
    "tuna": "https://pypi.tuna.tsinghua.edu.cn",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(directory, artifact, workers=4, chunk_size=CHUNK):
    remote, name, size, sha = artifact
    urls = [remote] if isinstance(remote, str) else remote
    urls = [url if url.startswith("https://") else f"{BASE}/{url}" for url in urls]
    target = directory / name
    if target.is_file() and target.stat().st_size == size and digest(target) == sha:
        print(f"Verified; skipping download: {name}", flush=True)
        return target
    parts = directory / (name + ".parts")
    parts.mkdir(exist_ok=True)
    count = (size + chunk_size - 1) // chunk_size

    def fetch(index):
        start = index * chunk_size
        end = min(start + chunk_size, size) - 1
        expected = end - start + 1
        part = parts / f"{index:04d}"
        for attempt in range(6):
            try:
                url = urls[attempt % len(urls)]
                have = part.stat().st_size if part.is_file() else 0
                if have > expected:
                    raise RuntimeError(f"Unexpected part size: {index}")
                if have == expected:
                    return
                request = Request(
                    url,
                    headers={"Range": f"bytes={start + have}-{end}"},
                )
                with urlopen(request, timeout=30) as response:
                    wanted = f"bytes {start + have}-{end}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != wanted:
                        raise RuntimeError("Server did not return the exact requested Range")
                    with part.open("ab") as output:
                        remaining = expected - have
                        while remaining:
                            block = response.read1(min(64 * 1024, remaining))
                            if not block:
                                raise RuntimeError("Part ended prematurely")
                            output.write(block)
                            remaining -= len(block)
                print(f"{name}: part {index + 1}/{count} complete ({urlparse(url).hostname})", flush=True)
                return
            except Exception as error:
                if attempt == 5:
                    raise RuntimeError(f"{name} part {index} download failed") from error
                # Do not print redirected URLs containing temporary signatures.
                print(f"{name}: part {index + 1} retry {attempt + 1} ({type(error).__name__}, HTTP={getattr(error, 'code', None)})", flush=True)
                time.sleep(min(5 * (attempt + 1), 30))

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, range(count)))
    partial = directory / (name + ".incomplete")
    with partial.open("wb") as output:
        for index in range(count):
            with (parts / f"{index:04d}").open("rb") as source:
                while block := source.read(1024 * 1024):
                    output.write(block)
    if partial.stat().st_size != size or digest(partial) != sha:
        raise RuntimeError(f"{name}: Size or SHA256 verification failed; refusing installation")
    partial.replace(target)
    elapsed = time.monotonic() - started
    print(f"Size and SHA256 verified: {name} (elapsed {elapsed:.1f}s)", flush=True)
    return target


def public_artifact(requirement, mirror="aliyun"):
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s/]+)", requirement)
    if not match:
        raise ValueError("Public dependencies require a single pinned version name==version")
    name, version = match.groups()
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    print(f"Reading official size/SHA256 and compatible wheel metadata: {requirement}", flush=True)
    for attempt in range(3):
        try:
            request = Request(url, headers={"Accept-Encoding": "gzip"})
            with urlopen(request, timeout=15) as response:
                body = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                metadata = json.loads(body)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)
    ranks = {tag: index for index, tag in enumerate(sys_tags())}
    candidates = []
    for item in metadata["urls"]:
        if item["packagetype"] != "bdist_wheel" or item.get("yanked"):
            continue
        tags = parse_wheel_filename(item["filename"])[3]
        rank = min((ranks[tag] for tag in tags if tag in ranks), default=None)
        if rank is not None:
            candidates.append((rank, item["filename"], item))
    if not candidates:
        raise RuntimeError(f"No wheel matches the current Python/platform: {requirement}")
    item = min(candidates, key=lambda candidate: candidate[:2])[2]
    parsed = urlparse(item["url"])
    if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org":
        raise RuntimeError("Official metadata returned an unsupported download domain")
    order = [mirror, *(key for key in PUBLIC_MIRRORS if key != mirror)]
    urls = [PUBLIC_MIRRORS[key] + parsed.path for key in order] + [item["url"]]
    return urls, item["filename"], item["size"], item["digests"]["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--requirement", help="Pinned public dependency name==version")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mirror", choices=PUBLIC_MIRRORS, default="aliyun", help="Preferred public wheel mirror; fall back to other mirrors and the official source")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--target", type=Path)
    parser.add_argument("--ppu-package", action="append", choices=("torch", "viser"),
                        help="Download only selected PPU packages; omitted selection retains the legacy two-package behavior")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be in 1..16")
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.requirement:
        import importlib.metadata
        import subprocess
        import sys

        from packaging.requirements import Requirement

        if not re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s/]+)", args.requirement):
            parser.error("Public dependencies require a single pinned version name==version")
        spec = Requirement(args.requirement)
        if args.install and args.target is None:
            try:
                if importlib.metadata.version(spec.name) in spec.specifier:
                    print(f"Pinned version already installed: {args.requirement}", flush=True)
                    return
            except importlib.metadata.PackageNotFoundError:
                pass
        artifact = public_artifact(args.requirement, args.mirror)
        # Store public-package parts separately without changing existing PPU wheel resumption paths.
        wheel = download(args.directory, artifact, args.workers, 1024 * 1024)
        if args.install:
            command = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps"]
            if args.target:
                command.extend(["--target", str(args.target)])
            subprocess.run(command + [str(wheel)], check=True)
    else:
        selected = set(args.ppu_package or ("torch", "viser"))
        for artifact in ARTIFACTS:
            if artifact[0].split("/", 1)[0] in selected:
                download(args.directory, artifact)


if __name__ == "__main__":
    main()
