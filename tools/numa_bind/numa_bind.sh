#!/usr/bin/env bash
#
# Generic NUMA-local CPU and memory binding wrapper for multi-accelerator
# distributed training and inference workers (PPU / GPU).
#
# Works across server CPU topologies without host-specific lookup tables:
#   - AMD EPYC (CCD / L3 domains + SMT)
#   - Intel Xeon (Socket / SNC + shared LLC + Hyper-Threading)
#   - Hygon (4-core CCX / multi-NUMA die topologies + SMT)
#
# For each local worker, the script:
#   1. Detects physical accelerators via `ppu-smi` (or `nvidia-smi` fallback)
#      and resolves visible devices from CUDA_VISIBLE_DEVICES /
#      PPU_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES (indices or UUIDs).
#   2. Reads PCI/NUMA affinity from sysfs (/sys/bus/pci/devices/<BDF>/...)
#      with `topo -m` fallback if sysfs reports -1 or is unavailable.
#   3. Intersects with /proc/self/status Cpus_allowed_list & Mems_allowed_list
#      so container, cgroup, Kubernetes, and Slurm quotas are strictly respected.
#   4. Groups physical cores by SMT/HT siblings and L3 cache domains, assigning
#      disjoint contiguous L3 groups (when divisible) or L3-ordered physical
#      cores to each rank sharing a NUMA node.
#   5. Applies the configured NUMA memory policy and OpenMP thread count, then
#      runs `exec numactl ... -- <cmd> [args...]`.
#
# Usage:
#   # Print the full node binding plan without launching workers
#   bash tools/numa_bind/numa_bind.sh --plan
#
#   # Preview the exact numactl command for a single rank
#   LOCAL_RANK=0 bash tools/numa_bind/numa_bind.sh --dry-run -- python3 train.py
#
#   # Wrap torchrun / Slurm / OpenMPI workers (never wrap outer torchrun)
#   torchrun --no-python ... tools/numa_bind/numa_bind.sh python3 -u train.py ...
#   srun tools/numa_bind/numa_bind.sh python3 -u train.py ...
#
# Environment (all overridable):
#   LOCAL_RANK / SLURM_LOCALID / OMPI_COMM_WORLD_LOCAL_RANK / MPI_LOCALRANKID
#                        Worker local rank on this node
#   LOCAL_WORLD_SIZE / SLURM_NTASKS_PER_NODE / OMPI_COMM_WORLD_LOCAL_SIZE
#                        Workers on this node (default: visible device count)
#   CUDA_VISIBLE_DEVICES / PPU_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES
#                        Visible accelerator indices or UUIDs
#   NUMA_BIND_DISABLE    1 | true -> bypass binding and `exec "$@"` directly
#   NUMA_MEM_POLICY      bind (default) | preferred | local-socket | interleave | none
#   NUMA_SMT             1 (default, include SMT/HT siblings) | 0 (physical only)
#   NUMA_RESERVE_CORES   Physical cores reserved per NUMA for OS/IRQ (default: 0)
#   NUMA_OMP_THREADS     auto (default: allocated physical cores) | <int> | keep
#   NUMA_UNSET_OMP_BIND  1 (default, unset OMP_PLACES & OMP_PROC_BIND) | 0
#   NUMA_QUIET           1 -> suppress stderr bind-plan line (default: 0)
#   NUMA_SMI_BIN         Override accelerator SMI binary (ppu-smi / nvidia-smi)
#   PPU_SDK_ENVSETUP     Path to PPU SDK envsetup.sh (default: /usr/local/PPU_SDK/envsetup.sh)
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  numa_bind.sh --plan [--local-world-size <N>]
  numa_bind.sh --dry-run [--rank <R>] [--local-world-size <N>] [--] [cmd [args...]]
  numa_bind.sh [--rank <R>] [--local-world-size <N>] [--] <cmd> [args...]

Options:
  -h, --help                 Show this help message and exit
  --plan                     Print binding plan for all local ranks and exit
  --dry-run                  Print resolved numactl command for one rank and exit
  --rank <R>                 Explicit local rank override
  --local-world-size <N>     Explicit local worker count override
  --                         End of numa_bind.sh options

Key environment variables:
  NUMA_BIND_DISABLE=1        Bypass binding and exec command directly
  NUMA_MEM_POLICY            bind (default) | preferred | local-socket | interleave | none
  NUMA_SMT                   1 (default) | 0 (physical cores only)
  NUMA_RESERVE_CORES         Physical cores reserved per NUMA node (default: 0)
  NUMA_OMP_THREADS           auto (default) | <N> | keep
  NUMA_UNSET_OMP_BIND        1 (default) | 0
  NUMA_QUIET                 0 (default) | 1
EOF
}

MODE="exec"
ARG_RANK=""
ARG_LWS=""

while (( $# > 0 )); do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --plan)
      MODE="plan"
      shift
      ;;
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --rank)
      [[ $# -ge 2 ]] || { echo "ERROR: --rank requires an argument" >&2; exit 2; }
      ARG_RANK="$2"
      shift 2
      ;;
    --local-world-size)
      [[ $# -ge 2 ]] || { echo "ERROR: --local-world-size requires an argument" >&2; exit 2; }
      ARG_LWS="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      printf 'ERROR: Unknown option: %s (use -- before wrapped command)\n' "$1" >&2
      usage >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

_print_cmd_args() {
  local arg
  for arg in "$@"; do
    if [[ "$arg" =~ ^[A-Za-z0-9_./:=,@+-]+$ ]]; then
      printf ' %s' "$arg"
    else
      printf ' %q' "$arg"
    fi
  done
}

case "${NUMA_BIND_DISABLE:-0}" in
  1|true|TRUE|yes|YES)
    if [[ "$MODE" == "plan" ]]; then
      echo "NUMA binding disabled (NUMA_BIND_DISABLE=${NUMA_BIND_DISABLE})"
      exit 0
    fi
    (( $# > 0 )) || { echo "ERROR: No command provided" >&2; exit 2; }
    if [[ "$MODE" == "dry-run" ]]; then
      printf 'exec'
      _print_cmd_args "$@"
      printf '\n'
      exit 0
    fi
    exec "$@"
    ;;
esac

if [[ "$MODE" == "exec" && $# -eq 0 ]]; then
  usage >&2
  exit 2
fi

PPU_ENV="${PPU_SDK_ENVSETUP:-/usr/local/PPU_SDK/envsetup.sh}"
if [[ -z "${NUMA_SMI_BIN:-}" ]] \
  && ! command -v ppu-smi >/dev/null 2>&1 \
  && ! command -v nvidia-smi >/dev/null 2>&1 \
  && [[ -r "${PPU_ENV}" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "${PPU_ENV}" >/dev/null 2>&1 || true
  set -u
fi

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found in PATH" >&2; exit 2; }
if [[ "$MODE" == "exec" ]]; then
  command -v numactl >/dev/null 2>&1 || { echo "ERROR: numactl not found in PATH" >&2; exit 2; }
fi

PLAN_OUT=$(
  _NB_MODE="$MODE" \
  _NB_ARG_RANK="$ARG_RANK" \
  _NB_ARG_LWS="$ARG_LWS" \
  python3 - <<'PY'
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
SYSFS = Path(os.environ.get("_NUMA_BIND_SYSFS_ROOT", "/sys"))
PROC_STATUS = Path(os.environ.get("_NUMA_BIND_PROC_STATUS", "/proc/self/status"))


def parse_cpulist(text: str) -> list[int]:
    cpus: set[int] = set()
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
    cpus: set[int] = set()
    mems: set[int] = set()
    if PROC_STATUS.is_file():
        for line in PROC_STATUS.read_text().splitlines():
            if line.startswith("Cpus_allowed_list:"):
                cpus = set(parse_cpulist(line.split(":", 1)[1]))
            elif line.startswith("Mems_allowed_list:"):
                mems = set(parse_cpulist(line.split(":", 1)[1]))
    if not cpus:
        online = SYSFS / "devices/system/cpu/online"
        if online.is_file():
            cpus = set(parse_cpulist(online.read_text()))
    if not mems:
        online_nodes = SYSFS / "devices/system/node/online"
        if online_nodes.is_file():
            mems = set(parse_cpulist(online_nodes.read_text()))
    return cpus, mems


def norm_bdf(bdf: str) -> str:
    b = bdf.strip().lower()
    parts = b.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        b = f"{parts[0][4:]}:{parts[1]}:{parts[2]}"
    return b


def resolve_smi() -> tuple[str, str]:
    override = os.environ.get("NUMA_SMI_BIN", "").strip()
    if override:
        name = Path(override).name.lower()
        kind = "gpu" if "nvidia" in name else "ppu"
        return override, kind
    ppu = shutil.which("ppu-smi")
    if ppu:
        return ppu, "ppu"
    nv = shutil.which("nvidia-smi")
    if nv:
        return nv, "gpu"
    sys.exit("ERROR: Neither ppu-smi nor nvidia-smi found in PATH")


def _split_topo_header(ln: str) -> list[str]:
    raw_cols = [c.strip() for c in re.split(r"(?:\t+|\s{2,})", ln.strip()) if c.strip()]
    cols: list[str] = []
    multi_word = {"CPU Affinity", "NUMA Affinity", "PPU NUMA ID", "GPU NUMA ID"}
    for c in raw_cols:
        if c in multi_word:
            cols.append(c)
        else:
            cols.extend(c.split())
    return cols


def parse_topo_matrix(smi_bin: str) -> dict[int, tuple[int | None, list[int]]]:
    res: dict[int, tuple[int | None, list[int]]] = {}
    proc = subprocess.run([smi_bin, "topo", "-m"], capture_output=True, text=True)
    if proc.returncode != 0:
        return res
    lines = [ANSI_RE.sub("", ln) for ln in proc.stdout.splitlines() if ln.strip()]
    cpu_col = numa_col = None
    for ln in lines:
        if "CPU Affinity" in ln and "NUMA Affinity" in ln:
            cols = _split_topo_header(ln)
            if "CPU Affinity" in cols and "NUMA Affinity" in cols:
                cpu_col = cols.index("CPU Affinity")
                numa_col = cols.index("NUMA Affinity")
            continue
        if cpu_col is None:
            continue
        m = re.match(r"^\s*(?:PPU|GPU)(\d+)\s+(.*)$", ln)
        if not m:
            continue
        idx = int(m.group(1))
        fields = ln.strip().split()
        if len(fields) > max(cpu_col, numa_col) + 1:
            cpu_tok = fields[cpu_col + 1]
            cpulist = parse_cpulist(cpu_tok) if re.match(r"^\d", cpu_tok) else []
            numa_tok = fields[numa_col + 1]
            numa = int(numa_tok.split(",")[0].split("-")[0]) if re.match(r"^\d+", numa_tok) else None
            res[idx] = (numa, cpulist)
    return res


def detect_physical_devices(smi_bin: str, kind: str) -> list[dict]:
    devs: list[dict] = []
    qflag = "--query-gpu=index,pci.bus_id,uuid" if kind == "gpu" else "--query-ppu=index,pci.bus_id,uuid"
    prefix = "GPU" if kind == "gpu" else "PPU"
    proc = subprocess.run([smi_bin, qflag, "--format=csv,noheader"], capture_output=True, text=True)
    if proc.returncode == 0:
        for ln in proc.stdout.splitlines():
            if not ln.strip():
                continue
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                devs.append(
                    {
                        "index": int(parts[0]),
                        "label": f"{prefix}{int(parts[0])}",
                        "bdf": norm_bdf(parts[1]),
                        "uuid": parts[2],
                    }
                )
    if not devs:
        topo = parse_topo_matrix(smi_bin)
        for idx in sorted(topo):
            devs.append({"index": idx, "label": f"{prefix}{idx}", "bdf": "", "uuid": ""})
    if not devs:
        sys.exit(f"ERROR: Failed to detect accelerator devices via {smi_bin}")
    return devs


def resolve_visible_devices(all_devs: list[dict]) -> list[dict]:
    vis = None
    for env_key in ("CUDA_VISIBLE_DEVICES", "PPU_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        val = os.environ.get(env_key)
        if val is not None:
            vis = val
            break
    if not vis or not vis.strip():
        return all_devs
    by_idx = {str(d["index"]): d for d in all_devs}
    by_uuid = {d["uuid"]: d for d in all_devs if d["uuid"]}
    selected = []
    for tok in [t.strip() for t in vis.split(",") if t.strip()]:
        if tok in by_idx:
            selected.append(by_idx[tok])
        elif tok in by_uuid:
            selected.append(by_uuid[tok])
        else:
            sys.exit(f"ERROR: Visible device token not found in SMI output: {tok}")
    return selected


def get_device_affinity(dev: dict, smi_bin: str, topo_cache: dict) -> tuple[int | None, list[int]]:
    bdf = dev["bdf"]
    numa = None
    cpus: list[int] = []
    if bdf:
        sys_dir = SYSFS / "bus/pci/devices" / bdf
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
            topo_cache.update(parse_topo_matrix(smi_bin))
        if dev["index"] in topo_cache:
            t_numa, t_cpus = topo_cache[dev["index"]]
            if numa is None:
                numa = t_numa
            if not cpus:
                cpus = t_cpus
    return numa, cpus


def group_cores_by_l3(pool: set[int]) -> list[list[tuple[int, ...]]]:
    phys_cores: dict[int, tuple[int, ...]] = {}
    core_l3: dict[int, tuple[int, ...]] = {}
    for c in sorted(pool):
        sib_path = SYSFS / f"devices/system/cpu/cpu{c}/topology/thread_siblings_list"
        try:
            sibs = tuple(sorted(s for s in parse_cpulist(sib_path.read_text()) if s in pool))
        except Exception:
            sibs = (c,)
        key = sibs[0]
        if key in phys_cores:
            continue
        phys_cores[key] = sibs
        l3_key = None
        cache_dir = SYSFS / f"devices/system/cpu/cpu{c}/cache"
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


def resolve_local_socket_nodes(local_numa: int, allowed_mems: set[int]) -> list[int]:
    dist_path = SYSFS / f"devices/system/node/node{local_numa}/distance"
    online_path = SYSFS / "devices/system/node/online"
    if not dist_path.is_file():
        return [local_numa]
    try:
        dists = [int(x) for x in dist_path.read_text().split()]
        node_ids = parse_cpulist(online_path.read_text()) if online_path.is_file() else list(range(len(dists)))
    except Exception:
        return [local_numa]
    if len(node_ids) != len(dists):
        node_ids = list(range(len(dists)))
    node_dist = {nid: d for nid, d in zip(node_ids, dists) if (not allowed_mems or nid in allowed_mems)}
    if local_numa not in node_dist:
        return [local_numa]
    self_d = node_dist[local_numa]
    gt_self = sorted({d for d in node_dist.values() if d > self_d})
    # Multi-NUMA-per-socket topologies (e.g. Hygon 4-die/socket or Intel SNC)
    # expose >= 2 distance tiers above self (intra-socket < inter-socket).
    if len(gt_self) >= 2:
        intra_max = gt_self[0]
        return sorted(nid for nid, d in node_dist.items() if d <= intra_max)
    return [local_numa]


def resolve_local_rank(arg_rank: str, local_world_size: int) -> int:
    if arg_rank != "":
        raw = arg_rank
    else:
        raw = ""
        for k in (
            "LOCAL_RANK",
            "SLURM_LOCALID",
            "OMPI_COMM_WORLD_LOCAL_RANK",
            "MPI_LOCALRANKID",
            "PALS_LOCAL_RANKID",
        ):
            v = os.environ.get(k, "").strip()
            if v != "":
                raw = v
                break
        if raw == "":
            rank_env = os.environ.get("RANK", "").strip()
            ws_env = os.environ.get("WORLD_SIZE", "").strip()
            if rank_env != "" and (ws_env == "" or int(ws_env) <= local_world_size):
                raw = rank_env
    if raw == "":
        sys.exit(
            "ERROR: Could not determine local rank (set LOCAL_RANK, SLURM_LOCALID, "
            "OMPI_COMM_WORLD_LOCAL_RANK, or pass --rank)"
        )
    try:
        r = int(raw)
    except ValueError:
        sys.exit(f"ERROR: Invalid local rank: {raw}")
    if not (0 <= r < local_world_size):
        sys.exit(f"ERROR: Local rank {r} out of range [0, {local_world_size})")
    return r


def resolve_local_world_size(arg_lws: str, visible_count: int) -> int:
    raw = arg_lws
    if raw == "":
        for k in (
            "LOCAL_WORLD_SIZE",
            "SLURM_NTASKS_PER_NODE",
            "OMPI_COMM_WORLD_LOCAL_SIZE",
            "MPI_LOCALNRANKS",
            "PALS_LOCAL_SIZE",
        ):
            v = os.environ.get(k, "").strip()
            if v != "":
                raw = v
                break
    lws = int(raw) if raw != "" else visible_count
    if lws < 1 or lws > visible_count:
        sys.exit(f"ERROR: Invalid local world size {lws} for {visible_count} visible accelerators")
    return lws


def build_rank_plans(visible_devs: list[dict], local_world_size: int, smi_bin: str) -> list[dict]:
    allowed_cpus, allowed_mems = read_proc_status_lists()

    mem_policy = os.environ.get("NUMA_MEM_POLICY", "bind").strip().lower()
    valid_policies = ("bind", "preferred", "local-socket", "interleave", "none")
    if mem_policy not in valid_policies:
        sys.exit(f"ERROR: Invalid NUMA_MEM_POLICY={mem_policy!r}; expected one of {', '.join(valid_policies)}")

    smt_raw = os.environ.get("NUMA_SMT", "1").strip().lower()
    if smt_raw in ("1", "true", "yes", "on"):
        use_smt = True
    elif smt_raw in ("0", "false", "no", "off"):
        use_smt = False
    else:
        sys.exit(f"ERROR: Invalid NUMA_SMT={smt_raw!r}; expected 1 or 0")

    try:
        reserve_cores = int(os.environ.get("NUMA_RESERVE_CORES", "0").strip() or "0")
    except ValueError:
        sys.exit("ERROR: NUMA_RESERVE_CORES must be a non-negative integer")
    if reserve_cores < 0:
        sys.exit("ERROR: NUMA_RESERVE_CORES must be >= 0")

    omp_cfg = os.environ.get("NUMA_OMP_THREADS", "auto").strip().lower()
    if omp_cfg not in ("auto", "keep", ""):
        if not omp_cfg.isdigit() or int(omp_cfg) < 1:
            sys.exit(f"ERROR: Invalid NUMA_OMP_THREADS={omp_cfg!r}; expected auto, keep, or positive integer")

    topo_cache: dict = {}
    rank_info = []
    for r in range(local_world_size):
        dev = visible_devs[r]
        numa, local_cpus = get_device_affinity(dev, smi_bin, topo_cache)
        if numa is None:
            if len(allowed_mems) == 1:
                numa = next(iter(allowed_mems))
            elif mem_policy in ("none", "interleave"):
                numa = -1
            else:
                sys.exit(f"ERROR: Cannot determine NUMA node for rank {r} ({dev['label']} {dev['bdf']})")
        if numa >= 0 and allowed_mems and numa not in allowed_mems and mem_policy in ("bind", "preferred", "local-socket"):
            sys.exit(
                f"ERROR: NUMA node {numa} for rank {r} ({dev['label']}) "
                f"is outside Mems_allowed_list={sorted(allowed_mems)}"
            )
        pool = (set(local_cpus) & allowed_cpus) if local_cpus else set(allowed_cpus)
        if not pool:
            sys.exit(f"ERROR: Empty allowed CPU pool for rank {r} ({dev['label']}, NUMA{numa})")
        rank_info.append({"rank": r, "dev": dev, "numa": numa, "pool": pool})

    plans = []
    for ri in rank_info:
        r = ri["rank"]
        peers = [x["rank"] for x in rank_info if x["numa"] == ri["numa"]]
        pos = peers.index(r)
        k = len(peers)

        l3_groups = group_cores_by_l3(ri["pool"])
        total_phys = sum(len(g) for g in l3_groups)

        if reserve_cores == 0 and len(l3_groups) >= k and len(l3_groups) % k == 0:
            step = len(l3_groups) // k
            my_cores = [core for grp in l3_groups[pos * step : (pos + 1) * step] for core in grp]
            l3_assigned = step
        else:
            all_cores = [core for grp in l3_groups for core in grp]
            if reserve_cores > 0:
                if len(all_cores) < reserve_cores + k:
                    sys.exit(
                        f"ERROR: Not enough physical cores ({len(all_cores)}) on NUMA{ri['numa']} "
                        f"for NUMA_RESERVE_CORES={reserve_cores} and {k} ranks"
                    )
                all_cores = all_cores[reserve_cores:]
            if len(all_cores) < k:
                sys.exit(f"ERROR: Not enough physical cores ({len(all_cores)}) on NUMA{ri['numa']} for {k} ranks")
            per = len(all_cores) // k
            my_cores = all_cores[pos * per : (pos + 1) * per]
            l3_assigned = 0

        if use_smt:
            my_cpus = sorted(c for core in my_cores for c in core)
        else:
            my_cpus = sorted(core[0] for core in my_cores)

        phys_count = len(my_cores)
        cpu_list = format_cpulist(my_cpus)

        if mem_policy == "bind":
            mem_flag = f"--membind={ri['numa']}"
            mem_desc = f"bind:{ri['numa']}"
        elif mem_policy == "preferred":
            mem_flag = f"--preferred={ri['numa']}"
            mem_desc = f"prefer:{ri['numa']}"
        elif mem_policy == "local-socket":
            sock_nodes = resolve_local_socket_nodes(ri["numa"], allowed_mems)
            sock_str = format_cpulist(sock_nodes)
            mem_flag = f"--membind={sock_str}"
            mem_desc = f"bind:{sock_str}"
        elif mem_policy == "interleave":
            ilv_nodes = format_cpulist(sorted(allowed_mems)) if allowed_mems else str(ri["numa"])
            mem_flag = f"--interleave={ilv_nodes}"
            mem_desc = f"interleave:{ilv_nodes}"
        else:
            mem_flag = ""
            mem_desc = "none"

        if omp_cfg in ("auto", ""):
            omp_mode = "set"
            omp_val = str(phys_count)
        elif omp_cfg == "keep":
            omp_mode = "keep"
            omp_val = os.environ.get("OMP_NUM_THREADS", "unset")
        else:
            omp_mode = "set"
            omp_val = omp_cfg

        plans.append(
            {
                "rank": r,
                "dev": ri["dev"]["label"],
                "bdf": ri["dev"]["bdf"] or "unknown",
                "numa": ri["numa"],
                "cpus": cpu_list,
                "phys": phys_count,
                "logical": len(my_cpus),
                "l3_groups_total": len(l3_groups),
                "l3_assigned": l3_assigned,
                "pool_phys": total_phys,
                "mem_flag": mem_flag,
                "mem_desc": mem_desc,
                "omp_mode": omp_mode,
                "omp_val": omp_val,
            }
        )
    return plans


def main() -> None:
    mode = os.environ["_NB_MODE"]
    arg_rank = os.environ["_NB_ARG_RANK"]
    arg_lws = os.environ["_NB_ARG_LWS"]

    smi_bin, kind = resolve_smi()
    all_devs = detect_physical_devices(smi_bin, kind)
    visible_devs = resolve_visible_devices(all_devs)
    lws = resolve_local_world_size(arg_lws, len(visible_devs))
    plans = build_rank_plans(visible_devs, lws, smi_bin)

    if mode == "plan":
        print(
            f"# smi={Path(smi_bin).name} visible={len(visible_devs)} ranks={lws} "
            f"mem_policy={os.environ.get('NUMA_MEM_POLICY', 'bind')} "
            f"smt={os.environ.get('NUMA_SMT', '1')} "
            f"reserve_cores={os.environ.get('NUMA_RESERVE_CORES', '0')}"
        )
        for p in plans:
            l3_note = f" l3_domains={p['l3_assigned']}/{p['l3_groups_total']}" if p["l3_assigned"] else f" l3_domains=slice/{p['l3_groups_total']}"
            print(
                f"rank={p['rank']} dev={p['dev']} bdf={p['bdf']} numa={p['numa']} "
                f"cpus={p['cpus']} phys={p['phys']} logical={p['logical']}{l3_note} "
                f"mem={p['mem_desc']} omp={p['omp_val']}"
            )
        return

    local_rank = resolve_local_rank(arg_rank, lws)
    my = plans[local_rank]
    print(f"RANK_ID={shlex.quote(str(my['rank']))}")
    print(f"DEV_LABEL={shlex.quote(my['dev'])}")
    print(f"DEV_BDF={shlex.quote(my['bdf'])}")
    print(f"CPU_LIST={shlex.quote(my['cpus'])}")
    print(f"PHYS_CORES={shlex.quote(str(my['phys']))}")
    print(f"MEM_FLAG={shlex.quote(my['mem_flag'])}")
    print(f"MEM_DESC={shlex.quote(my['mem_desc'])}")
    print(f"OMP_MODE={shlex.quote(my['omp_mode'])}")
    print(f"OMP_VAL={shlex.quote(my['omp_val'])}")


if __name__ == "__main__":
    main()
PY
)

if [[ "$MODE" == "plan" ]]; then
  printf '%s\n' "$PLAN_OUT"
  exit 0
fi

eval "$PLAN_OUT"

NUMACTL_ARGS=("--physcpubind=${CPU_LIST}")
if [[ -n "${MEM_FLAG}" ]]; then
  NUMACTL_ARGS+=("${MEM_FLAG}")
fi

if [[ "$MODE" == "dry-run" ]]; then
  if [[ "${OMP_MODE}" == "set" ]]; then
    printf 'OMP_NUM_THREADS=%s ' "${OMP_VAL}"
  fi
  if [[ "${NUMA_UNSET_OMP_BIND:-1}" == "1" ]]; then
    printf 'OMP_PLACES= OMP_PROC_BIND= '
  fi
  printf 'numactl'
  _print_cmd_args "${NUMACTL_ARGS[@]}"
  if (( $# > 0 )); then
    printf ' --'
    _print_cmd_args "$@"
  fi
  printf '\n'
  exit 0
fi

if [[ "${OMP_MODE}" == "set" ]]; then
  export OMP_NUM_THREADS="${OMP_VAL}"
fi
if [[ "${NUMA_UNSET_OMP_BIND:-1}" == "1" ]]; then
  unset OMP_PLACES OMP_PROC_BIND
fi

if [[ "${NUMA_QUIET:-0}" != "1" ]]; then
  printf 'bind-plan rank=%s pid=%s dev=%s bdf=%s cpus=%s phys=%s mem=%s omp=%s\n' \
    "$RANK_ID" "$$" "$DEV_LABEL" "$DEV_BDF" "$CPU_LIST" "$PHYS_CORES" "$MEM_DESC" "${OMP_NUM_THREADS:-unset}" >&2
fi

exec numactl "${NUMACTL_ARGS[@]}" -- "$@"
