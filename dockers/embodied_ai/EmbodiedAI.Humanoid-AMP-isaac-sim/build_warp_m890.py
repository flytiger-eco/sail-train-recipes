"""Rebuild Warp 1.17 for M890 and verify SDK dynamic linkage without rendering probes."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "warp117_src"
SDK = Path("/usr/local/PPU_SDK/CUDA_SDK")
BASE_COMMIT = "f4c57f26f1e3936a89afd283e39fcabf6d548dc7"
BUILD_ARGS = [
    "--cuda-path", str(SDK), "--no-standalone", "--no-use-libmathdx",
    "--use-dynamic-cuda", "--quick", "--jobs", "4",
]


def m890_architectures(*args, **kwargs):
    return ["-gencode=arch=compute_89,code=sm_89"], ["--cuda-gpu-arch=sm_89"]


def main():
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=SRC, text=True
    ).strip()
    if commit != BASE_COMMIT:
        raise RuntimeError(f"Warp source baseline mismatch: {commit}")
    if not (SRC / "warp/bin/warp-clang.so").is_file():
        raise RuntimeError("Missing warp-clang.so; use setup to copy it from the current venv")
    os.environ["WARP_CACHE_PATH"] = str(ROOT / "warp_build_cache")
    sys.path.insert(0, str(SRC))
    import build_lib
    import warp._src.build_dll as build_dll

    build_dll._get_architectures_cu12 = m890_architectures
    build_dll._get_architectures_cu13 = m890_architectures
    os.chdir(SRC)
    result = build_lib.main(BUILD_ARGS)
    if result:
        return result
    linked = subprocess.check_output(
        ["ldd", str(SRC / "warp/bin/warp.so")], text=True
    )
    for library in ("libcudart.so.13", "libnvrtc.so.13"):
        if f"{SDK}/lib64/{library}" not in linked:
            raise RuntimeError(f"Warp is not dynamically linked to the specified SDK: {library}")
    print("Warp M890 build and dynamic linkage checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
