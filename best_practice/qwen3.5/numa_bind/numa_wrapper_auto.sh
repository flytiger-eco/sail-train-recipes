#!/usr/bin/env bash
#
# Generic NUMA-local CCD/SMT auto-binding wrapper for PPU torchrun workers.
#
# For each worker (identified by LOCAL_RANK / LOCAL_WORLD_SIZE):
#   1. Detects physical PPUs via `ppu-smi --query-ppu` and resolves visible
#      device mapping from CUDA_VISIBLE_DEVICES / PPU_VISIBLE_DEVICES (indices
#      or UUIDs, any order or subset).
#   2. Queries each PPU's NUMA node and local CPU pool from sysfs PCI attributes
#      (/sys/bus/pci/devices/<BDF>/{numa_node,local_cpulist}), falling back to
#      `ppu-smi topo -m` if sysfs reports -1 or is unavailable.
#   3. Intersects with /proc/self/status Cpus_allowed_list & Mems_allowed_list
#      so container/cgroup/Slurm boundaries are never exceeded.
#   4. Groups physical cores by SMT siblings and L3 cache (CCD) domains, then
#      assigns disjoint contiguous CCDs (or L3-ordered physical cores when CCD
#      count is not divisible by ranks-per-NUMA) to each rank on the same NUMA.
#   5. Sets OMP_NUM_THREADS to the allocated physical core count (override via
#      NUMA_OMP_THREADS), unsets OMP_PLACES / OMP_PROC_BIND to prevent narrow
#      child-process masks, and runs `exec numactl --physcpubind --membind`.
#
# Usage:
#   torchrun --no-python ... ./numa_wrapper_auto.sh python3 -u train.py ...
#
# Environment:
#   LOCAL_RANK           Worker local rank set by torchrun (required)
#   LOCAL_WORLD_SIZE     Workers on this node (defaults to visible PPU count)
#   CUDA_VISIBLE_DEVICES / PPU_VISIBLE_DEVICES  Visible PPU indices or UUIDs
#   NUMA_OMP_THREADS     Override auto-detected physical-core OMP_NUM_THREADS
set -euo pipefail

if ! command -v ppu-smi >/dev/null 2>&1 && [[ -r /usr/local/PPU_SDK/envsetup.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/PPU_SDK/envsetup.sh >/dev/null 2>&1 || true
  set -u
fi

command -v numactl >/dev/null 2>&1 || { echo "ERROR: numactl not found in PATH" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found in PATH" >&2; exit 2; }

[[ -n "${LOCAL_RANK-}" ]] || { echo "ERROR: LOCAL_RANK is not set" >&2; exit 2; }
(( $# > 0 )) || { echo "Usage: LOCAL_RANK=<r> $0 <cmd> [args...]" >&2; exit 2; }

PLAN=$(python3 - <<'PY'
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def parse_cpulist(text: str) -> list[int]:
    cpus = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def format_cpulist(cpus: list[int]) -> str:
    if not cpus:
        return ""
    s = sorted(set(cpus))
    ranges = []
    start = prev = s[0]
    for c in s[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def read_proc_status_lists() -> tuple[set[int], set[int]]:
    cpus, mems = set(), set()
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("Cpus_allowed_list:"):
            cpus = set(parse_cpulist(line.split(":", 1)[1]))
        elif line.startswith("Mems_allowed_list:"):
            mems = set(parse_cpulist(line.split(":", 1)[1]))
    return cpus, mems


def norm_bdf(bdf: str) -> str:
    b = bdf.strip().lower()
    parts = b.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        b = f"{parts[0][4:]}:{parts[1]}:{parts[2]}"
    return b


def parse_topo_matrix() -> dict[int, tuple[int | None, list[int]]]:
    res = {}
    proc = subprocess.run(["ppu-smi", "topo", "-m"], capture_output=True, text=True)
    if proc.returncode != 0:
        return res
    lines = [ANSI_RE.sub("", ln) for ln in proc.stdout.splitlines() if ln.strip()]
    cpu_col = numa_col = None
    for ln in lines:
        if "CPU Affinity" in ln and "NUMA Affinity" in ln:
            cols = [c.strip() for c in re.split(r"\s{2,}", ln.strip())]
            cpu_col = cols.index("CPU Affinity")
            numa_col = cols.index("NUMA Affinity")
            continue
        if cpu_col is None:
            continue
        m = re.match(r"^\s*PPU(\d+)\s+(.*)$", ln)
        if not m:
            continue
        idx = int(m.group(1))
        fields = ln.strip().split()
        if len(fields) > max(cpu_col, numa_col) + 1:
            cpulist = parse_cpulist(fields[cpu_col + 1])
            numa_tok = fields[numa_col + 1]
            numa = int(numa_tok.split(",")[0].split("-")[0]) if re.match(r"^\d+", numa_tok) else None
            res[idx] = (numa, cpulist)
    return res


def detect_physical_ppus() -> list[dict]:
    ppus = []
    proc = subprocess.run(
        ["ppu-smi", "--query-ppu=index,pci.bus_id,uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        for ln in proc.stdout.splitlines():
            if not ln.strip():
                continue
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                ppus.append({"index": int(parts[0]), "bdf": norm_bdf(parts[1]), "uuid": parts[2]})
    if not ppus:
        topo = parse_topo_matrix()
        for idx in sorted(topo):
            ppus.append({"index": idx, "bdf": "", "uuid": ""})
    if not ppus:
        sys.exit("ERROR: Failed to detect PPU devices via ppu-smi")
    return ppus


def resolve_visible_ppus(all_ppus: list[dict]) -> list[dict]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None:
        vis = os.environ.get("PPU_VISIBLE_DEVICES")
    if not vis or not vis.strip():
        return all_ppus
    by_idx = {str(p["index"]): p for p in all_ppus}
    by_uuid = {p["uuid"]: p for p in all_ppus if p["uuid"]}
    selected = []
    for tok in [t.strip() for t in vis.split(",") if t.strip()]:
        if tok in by_idx:
            selected.append(by_idx[tok])
        elif tok in by_uuid:
            selected.append(by_uuid[tok])
        else:
            sys.exit(f"ERROR: Visible device token not found in ppu-smi: {tok}")
    return selected


def get_ppu_affinity(ppu: dict, topo_cache: dict) -> tuple[int | None, list[int]]:
    bdf = ppu["bdf"]
    numa = None
    cpus: list[int] = []
    if bdf:
        sys_dir = Path("/sys/bus/pci/devices") / bdf
        if sys_dir.is_dir():
            try:
                val = int((sys_dir / "numa_node").read_text().strip())
                if val >= 0:
                    numa = val
            except Exception:
                pass
            try:
                cpus = parse_cpulist((sys_dir / "local_cpulist").read_text())
            except Exception:
                pass
    if numa is None or not cpus:
        if not topo_cache:
            topo_cache.update(parse_topo_matrix())
        if ppu["index"] in topo_cache:
            t_numa, t_cpus = topo_cache[ppu["index"]]
            if numa is None:
                numa = t_numa
            if not cpus:
                cpus = t_cpus
    return numa, cpus


def group_cores_by_l3(pool: set[int]) -> list[list[tuple[int, ...]]]:
    phys_cores: dict[int, tuple[int, ...]] = {}
    core_l3: dict[int, tuple[int, ...]] = {}
    for c in sorted(pool):
        sib_path = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        try:
            sibs = tuple(sorted(s for s in parse_cpulist(sib_path.read_text()) if s in pool))
        except Exception:
            sibs = (c,)
        key = sibs[0]
        if key in phys_cores:
            continue
        phys_cores[key] = sibs
        l3_key = None
        cache_dir = Path(f"/sys/devices/system/cpu/cpu{c}/cache")
        if cache_dir.is_dir():
            for idx_dir in sorted(cache_dir.glob("index*")):
                try:
                    if (idx_dir / "level").read_text().strip() == "3":
                        shared = sorted(
                            s for s in parse_cpulist((idx_dir / "shared_cpu_list").read_text()) if s in pool
                        )
                        l3_key = tuple(shared)
                        break
                except Exception:
                    continue
        core_l3[key] = l3_key if l3_key else tuple(sorted(pool))

    l3_groups: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for key in sorted(phys_cores):
        l3_groups.setdefault(core_l3[key], []).append(phys_cores[key])
    return [l3_groups[g] for g in sorted(l3_groups, key=lambda x: x[0])]


def main() -> None:
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
    except Exception:
        sys.exit(f"ERROR: Invalid LOCAL_RANK: {os.environ.get('LOCAL_RANK', 'unset')}")

    allowed_cpus, allowed_mems = read_proc_status_lists()
    all_ppus = detect_physical_ppus()
    visible_ppus = resolve_visible_ppus(all_ppus)

    lws_env = os.environ.get("LOCAL_WORLD_SIZE", "").strip()
    local_world_size = int(lws_env) if lws_env else len(visible_ppus)
    if local_world_size < 1 or local_world_size > len(visible_ppus):
        sys.exit(f"ERROR: Invalid LOCAL_WORLD_SIZE={local_world_size} for {len(visible_ppus)} visible PPUs")
    if not (0 <= local_rank < local_world_size):
        sys.exit(f"ERROR: LOCAL_RANK={local_rank} out of range [0, {local_world_size})")

    topo_cache: dict = {}
    rank_info = []
    for r in range(local_world_size):
        ppu = visible_ppus[r]
        numa, local_cpus = get_ppu_affinity(ppu, topo_cache)
        if numa is None:
            if len(allowed_mems) == 1:
                numa = next(iter(allowed_mems))
            else:
                sys.exit(f"ERROR: Cannot determine NUMA node for rank {r} (PPU{ppu['index']} {ppu['bdf']})")
        if allowed_mems and numa not in allowed_mems:
            sys.exit(
                f"ERROR: NUMA node {numa} for rank {r} (PPU{ppu['index']}) "
                f"is outside Mems_allowed_list={sorted(allowed_mems)}"
            )
        pool = (set(local_cpus) & allowed_cpus) if local_cpus else set(allowed_cpus)
        if not pool:
            sys.exit(f"ERROR: Empty allowed CPU pool for rank {r} (PPU{ppu['index']}, NUMA{numa})")
        rank_info.append({"rank": r, "ppu": ppu, "numa": numa, "pool": pool})

    my = rank_info[local_rank]
    peers = [ri["rank"] for ri in rank_info if ri["numa"] == my["numa"]]
    pos = peers.index(local_rank)
    k = len(peers)

    ccds = group_cores_by_l3(my["pool"])
    if len(ccds) >= k and len(ccds) % k == 0:
        step = len(ccds) // k
        my_cores = [core for ccd in ccds[pos * step : (pos + 1) * step] for core in ccd]
    else:
        all_cores = [core for ccd in ccds for core in ccd]
        if len(all_cores) < k:
            sys.exit(f"ERROR: Not enough physical cores ({len(all_cores)}) on NUMA{my['numa']} for {k} ranks")
        per = len(all_cores) // k
        my_cores = all_cores[pos * per : (pos + 1) * per]

    my_cpus = sorted(c for core in my_cores for c in core)
    phys_count = len(my_cores)
    cpu_list = format_cpulist(my_cpus)

    print(f"CPU_LIST={shlex.quote(cpu_list)}")
    print(f"NUMA_NODE={shlex.quote(str(my['numa']))}")
    print(f"PHYS_CORES={shlex.quote(str(phys_count))}")
    print(f"PPU_IDX={shlex.quote(str(my['ppu']['index']))}")
    print(f"PPU_BDF={shlex.quote(my['ppu']['bdf'] or 'unknown')}")


if __name__ == "__main__":
    main()
PY
)

eval "$PLAN"

# Default OMP_NUM_THREADS to the allocated physical core count; override with NUMA_OMP_THREADS.
export OMP_NUM_THREADS="${NUMA_OMP_THREADS:-$PHYS_CORES}"
unset OMP_PLACES OMP_PROC_BIND

printf 'bind-plan rank=%s pid=%s ppu=%s bdf=%s cpus=%s numa=%s omp=%s\n' \
  "$LOCAL_RANK" "$$" "$PPU_IDX" "$PPU_BDF" "$CPU_LIST" "$NUMA_NODE" "$OMP_NUM_THREADS" >&2

exec numactl --physcpubind="$CPU_LIST" --membind="$NUMA_NODE" "$@"
