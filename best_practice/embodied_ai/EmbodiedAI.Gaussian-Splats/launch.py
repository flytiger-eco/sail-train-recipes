"""Launch the archived Gaussian experiment in isolated, offline containers."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXAMPLE = Path("examples/python/gaussian-splats")
SCENE = "gaussian_splats_local.usda"
BLENDER = "/blender"
KERNEL = BLENDER + "/5.3/scripts/addons_core/cycles/lib/kernel_sm_86.cubin.zst"


def configured(name):
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"Set {name} to an absolute path")
    p = Path(value)
    if not p.is_absolute() or not p.exists():
        raise ValueError(f"Missing absolute path for {name}: {value}")
    return p.resolve()


def stage_inputs(dst):
    src = configured("ASSET_ROOT")
    for line in (ROOT / "assets.sha256").read_text().splitlines():
        expected, rel = line.split()
        path = src / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected asset or Git LFS pointer: {path}")
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst / rel)
    scene = src / EXAMPLE / SCENE
    if not scene.is_file():
        scene = src / EXAMPLE / "gaussian_splats.usda"
    text, count = re.subn(r"@[^@\n]*cactus-100\.usdc@", "@./cactus-100.usdc@", scene.read_text())
    if count != 1:
        raise ValueError("Expected one cactus-100.usdc reference in the source USD")
    (dst / EXAMPLE / SCENE).write_text(text)


def idle_cards(value):
    if not re.fullmatch(r"\d+(,\d+)*", value):
        raise ValueError("Set GPUS to the selected physical card indices, for example 0 or 0,1")
    ids = list(map(int, value.split(",")))
    if len(ids) not in (1, 2, 4, 8) or len(set(ids)) != len(ids):
        raise ValueError("Choose 1, 2, 4 or 8 distinct cards")
    lines = subprocess.check_output(
        ["ppu-smi", "--query-ppu=index,memory.used,utilization.ppu", "--format=csv,noheader,nounits"],
        text=True,
    )
    states = {
        i: (mem, util)
        for i, mem, util in (map(int, r.split(",")) for r in lines.splitlines() if r.strip())
    }
    for i in ids:
        if i not in states or states[i][1] or states[i][0] > 32:
            raise RuntimeError(f"Card {i} is missing or busy: {states.get(i)}")
    return ids


def run(mode, batch, gpu=None, rank=0, parts=1, shared=None):
    out = batch / f"card{rank}"
    out.mkdir()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "--entrypoint",
        "bash",
        "-e",
        "HOME=/out",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "WARP_CACHE_PATH=/out/cache",
        "-e",
        f"b={BLENDER}",
    ]

    def mount(path, dest, writable=False):
        cmd.extend(["-v", f"{path}:{dest}:" + ("rw" if writable else "ro")])

    mount(ROOT, "/recipe")
    mount(out, "/out", True)
    if gpu is not None:
        for node in ("alixpu", "alixpu_ctl", f"alixpu_ppu{gpu}"):
            cmd.append(f"--device=/dev/{node}")
    if mode in ("build", "quality"):
        mount(configured("BLENDER_ROOT"), BLENDER)
    if mode != "build":
        mount(configured("WARP_VENV"), "/venv")
        mount(configured("USD_DEPS"), "/deps")
        mount(Path(os.environ["INPUTS"]), "/assets")
        cmd.extend(["-w", f"/assets/{EXAMPLE}", "-e", f"SCENE={SCENE}", "-e", "PRODUCT_INDEX=0"])
    if mode == "quality":
        mount(configured("CYCLES_KERNEL"), KERNEL)
        if os.getenv("GL_LIBS"):
            mount(configured("GL_LIBS"), "/gl")
        samples = int(os.getenv("SAMPLES", "512"))
        if samples <= 0:
            raise ValueError("SAMPLES must be positive")
        cmd.extend(
            [
                "-e",
                f"SAMPLES={samples}",
                "-e",
                "GS_ORDER=cameraZ",
                "-e",
                "DENOISE=1",
                "-e",
                "PIXEL_BOX=1",
            ]
        )
    if mode == "performance":
        mount(shared, "/ipc", True)
        cmd.extend(
            [
                "-e",
                f"PPU_ID={rank}",
                "-e",
                f"PARTS={parts}",
                "-e",
                "TEST=4",
                "-e",
                "MODES",
                "-e",
                "FRAMES",
            ]
        )
    image = os.environ["IMAGE"]
    if not image or image.startswith("-"):
        raise ValueError("Supply a local SDK image")
    cmd.extend([image, "/recipe/container.sh", mode])
    # Keep logs per worker so simultaneous kernel builds do not interleave.
    with (out / "run.log").open("w") as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "build", "quality", "performance"])
    mode = parser.parse_args().mode
    cards = []
    if mode in ("quality", "performance"):
        cards = idle_cards(os.getenv("GPUS", ""))
        if mode == "quality" and len(cards) != 1:
            parser.error("Quality uses one card")
    parent = Path(os.environ["OUTPUT_ROOT"]).resolve()
    if parent == ROOT or ROOT in parent.parents:
        parser.error("OUTPUT_ROOT must be outside the recipe")
    parent.mkdir(exist_ok=True, parents=True)
    batch = Path(tempfile.mkdtemp(prefix=mode + "-", dir=parent))
    print("Results", batch, flush=True)
    with tempfile.TemporaryDirectory(prefix="gaussian-") as d:
        if mode != "build":
            stage_inputs(Path(d))
            os.environ["INPUTS"] = d
        if mode == "performance":
            sys.path.insert(0, str(ROOT / "renderer"))
            from ipc import benchmark

            benchmark(cards, batch, run, idle_cards)
        else:
            proc = run(mode, batch, cards[0] if cards else None)
            if proc.wait() != 0:
                raise RuntimeError(f"Container failed, inspect {batch}/card0/run.log")
            result = {"check": "validated.txt", "build": "ppu.cubin.zst", "quality": "hybrid.png"}[mode]
            if not (batch / "card0" / result).stat().st_size:
                raise RuntimeError(f"Missing {result}")
            print(batch / "card0" / result)


if __name__ == "__main__":
    main()
