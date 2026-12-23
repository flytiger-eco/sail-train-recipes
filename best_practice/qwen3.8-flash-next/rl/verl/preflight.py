"""Check an exclusive single-node allocation before starting this container's Ray head."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def check_idle(snapshot, board):
    model, count = {"810e": ("PPU-ZW810E", 16), "m890p": ("ZW-M890P", 8)}[board]
    if "no running processes found" not in snapshot.lower():
        raise SystemExit("Cannot confirm that all devices are idle")
    for card in range(count):
        match = re.search(
            rf"\|\s*{card}\s+{model}[^\n]*\n[^\n]*?\|\s*(\d+)MiB /[^\n]*?\|\s*(\d+)%",
            snapshot,
        )
        if not match or int(match[1]) >= 128 or int(match[2]) != 0:
            raise SystemExit(f"Device {card} is busy, not visible or does not match {model}")


def topology_matches(board):
    count, physical = {"810e": (16, 96), "m890p": (8, 128)}[board]
    high, low = ("48-95,144-191", "0-47,96-143") if board == "810e" else ("64-127,192-255", "0-63,128-191")
    topo = subprocess.check_output(["ppu-smi", "topo", "-m"], text=True, timeout=20)
    rows = [line.split() for line in topo.splitlines()]
    for card in range(count):
        expected = high if card % 8 < 4 else low
        if not any(len(row) > 3 and row[0] == f"PPU{card}" and row[-3] == expected for row in rows):
            return False
    if not set(range(physical * 2)) <= os.sched_getaffinity(0):
        return False
    for core in range(physical):
        root = Path(f"/sys/devices/system/cpu/cpu{core}")
        siblings = (root / "topology/thread_siblings_list").read_text().strip()
        if siblings != f"{core},{core + physical}":
            return False
        if board == "m890p":
            start = core // 8 * 8
            shared = (root / "cache/index3/shared_cpu_list").read_text().strip()
            if shared != f"{start}-{start + 7},{start + 128}-{start + 135}":
                return False
    return True


def preflight(board, memory, operators):
    layout = "off"
    if memory:
        scratch = Path("/swap")
        if not os.path.ismount(scratch) or not os.access(scratch, os.W_OK):
            raise SystemExit("Mount a writable local SSD at /swap")
        if shutil.disk_usage(scratch).free < 2**40:
            raise SystemExit("Reserve at least 1 TiB on the swap SSD")
        available = next(
            s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")
        )
        if int(available.split()[1]) < {"810e": 1_350_000_000, "m890p": 1_800_000_000}[board]:
            raise SystemExit("Insufficient available host memory for optimizer staging")
    bind = os.environ.get("BIND_CPU", "auto")
    if bind not in ("auto", "0", "1"):
        raise SystemExit("BIND_CPU must be auto, 0 or 1")
    if bind == "1" and not operators:
        raise SystemExit("BIND_CPU=1 requires WITH_OPERATORS=1 (patch 04)")
    if operators and bind != "0":
        try:
            matches = topology_matches(board)
        except (OSError, subprocess.SubprocessError):
            matches = False
        if matches:
            layout = board
        elif bind == "1":
            raise SystemExit("Unsupported CPU topology or CPU allocation")
        else:
            print("Topology differs from reference. Leaving CPU affinity unchanged.", file=sys.stderr)
    for attempt in range(3):
        if attempt:
            time.sleep(15)
        check_idle(subprocess.check_output(["ppu-smi"], text=True, timeout=20), board)
    return layout


if __name__ == "__main__":
    print(preflight(sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"))
