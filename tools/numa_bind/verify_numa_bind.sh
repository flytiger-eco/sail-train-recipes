#!/usr/bin/env bash
#
# Verification and topology inspection helper for tools/numa_bind/numa_bind.sh.
#
# Modes:
#   1. Host topology & auto-binding plan summary (no model or torchrun needed):
#        bash tools/numa_bind/verify_numa_bind.sh --topo
#
#   2. Pre-flight check across all local ranks (~2s, validates disjoint CPUs,
#      exact Cpus_allowed_list match, and active numa_maps memory policy):
#        bash tools/numa_bind/verify_numa_bind.sh --preflight
#
#   3. Runtime worker check from a live training log (main thread, threads,
#      child processes, and numa_maps memory policy):
#        bash tools/numa_bind/verify_numa_bind.sh --log /path/to/train.log
#
#   4. Single PID detailed check:
#        bash tools/numa_bind/verify_numa_bind.sh --pid <WORKER_PID>
#
# Environment (all overridable):
#   WRAPPER         Binding wrapper executable (default: ./numa_bind.sh)
#   NPROC_PER_NODE  Worker count for --preflight (default: auto-detected from --plan)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
WRAPPER="${WRAPPER:-${SCRIPT_DIR}/numa_bind.sh}"

usage() {
  cat <<'EOF'
Usage:
  verify_numa_bind.sh --topo
  verify_numa_bind.sh --preflight
  verify_numa_bind.sh --log <train.log>
  verify_numa_bind.sh --pid <worker_pid>
EOF
}

show_topo() {
  [[ -x "$WRAPPER" ]] || { printf 'ERROR: Wrapper is not executable: %s\n' "$WRAPPER" >&2; exit 2; }
  printf '=== Auto-Binding Plan ===\n'
  "$WRAPPER" --plan
  if command -v numactl >/dev/null 2>&1; then
    printf '\n=== Host NUMA Hardware ===\n'
    numactl --hardware
  fi
}

check_pid() {
  local pid="$1"
  if [[ ! -r "/proc/${pid}/status" ]]; then
    printf 'ERROR: Process %s not readable or already exited\n' "$pid" >&2
    return 1
  fi
  printf 'Main thread Cpus_allowed_list:\n'
  grep '^Cpus_allowed_list:' "/proc/${pid}/status"

  printf 'Memory binding policy (numa_maps):\n'
  awk '$2 ~ /^(bind|prefer|interleave):/ {print $2}' "/proc/${pid}/numa_maps" | sort -u

  printf 'Per-thread Cpus_allowed_list (unique):\n'
  for status in /proc/"${pid}"/task/*/status; do
    [[ -r "$status" ]] || continue
    awk '/^Cpus_allowed_list:/ {print $2}' "$status"
  done | sort -u

  printf 'Child process Cpus_allowed_list (unique):\n'
  local children
  children=$(ps -o pid= --ppid "$pid" || true)
  if [[ -n "$children" ]]; then
    for child in $children; do
      [[ -r "/proc/${child}/status" ]] || continue
      awk '/^Cpus_allowed_list:/ {print $2}' "/proc/${child}/status"
    done | sort -u
  else
    printf '(no child processes)\n'
  fi
}

check_log() {
  local log_file="$1"
  [[ -r "$log_file" ]] || { printf 'ERROR: Log file not readable: %s\n' "$log_file" >&2; exit 2; }
  local lines
  lines=$(grep '^bind-plan ' "$log_file" | sort -t= -k2,2n || true)
  [[ -n "$lines" ]] || { printf 'ERROR: No bind-plan lines found in %s\n' "$log_file" >&2; exit 2; }

  while read -r line; do
    local rank pid main_cpus mem_bind task_cpus child_cpus
    rank=$(printf '%s\n' "$line" | sed -n 's/.*rank=\([0-9]*\).*/\1/p')
    pid=$(printf '%s\n' "$line" | sed -n 's/.*pid=\([0-9]*\).*/\1/p')
    if [[ ! -r "/proc/${pid}/status" ]]; then
      printf 'rank=%s pid=%s (exited)\n' "$rank" "$pid"
      continue
    fi
    main_cpus=$(awk '/^Cpus_allowed_list:/ {print $2}' "/proc/${pid}/status")
    mem_bind=$(awk '$2 ~ /^(bind|prefer|interleave):/ {print $2}' "/proc/${pid}/numa_maps" | sort -u | paste -sd, -)
    task_cpus=$(for s in /proc/"${pid}"/task/*/status; do [[ -r "$s" ]] || continue; awk '/^Cpus_allowed_list:/ {print $2}' "$s"; done | sort -u | paste -sd';' -)
    child_cpus=$(for c in $(ps -o pid= --ppid "$pid" || true); do [[ -r "/proc/${c}/status" ]] || continue; awk '/^Cpus_allowed_list:/ {print $2}' "/proc/${c}/status"; done | sort -u | paste -sd';' -)
    printf 'rank=%s pid=%s main=%s mem=%s tasks=[%s] children=[%s]\n' \
      "$rank" "$pid" "$main_cpus" "${mem_bind:-none}" "${task_cpus:-none}" "${child_cpus:-none}"
  done <<< "$lines"
}

run_preflight() {
  [[ -x "$WRAPPER" ]] || { printf 'ERROR: Wrapper is not executable: %s\n' "$WRAPPER" >&2; exit 2; }
  command -v torchrun >/dev/null 2>&1 || { echo "ERROR: torchrun not found in PATH" >&2; exit 2; }
  command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found in PATH" >&2; exit 2; }

  local nproc="${NPROC_PER_NODE:-}"
  if [[ -z "$nproc" ]]; then
    nproc=$("$WRAPPER" --plan | grep -c '^rank=' || true)
    [[ "$nproc" -ge 1 ]] || { echo "ERROR: Could not auto-detect NPROC_PER_NODE from --plan" >&2; exit 2; }
  fi

  local tmp_out
  tmp_out=$(mktemp)
  trap 'rm -f "${tmp_out:-}"' RETURN

  NUMA_QUIET=0 torchrun --standalone --nnodes=1 --nproc_per_node="${nproc}" \
    --no-python "$WRAPPER" bash -ec '
      cpus=$(awk "/^Cpus_allowed_list:/ {print \$2}" /proc/self/status)
      mem=$(awk "\$2 ~ /^(bind|prefer|interleave):/ {print \$2}" /proc/self/numa_maps | sort -u | paste -sd, -)
      printf "verify rank=%s cpus=%s mem=%s omp=%s\n" "$LOCAL_RANK" "$cpus" "${mem:-none}" "${OMP_NUM_THREADS:-unset}"
    ' 2>&1 | tee "$tmp_out"

  python3 - "$tmp_out" "$nproc" <<'PY'
import re
import sys
from pathlib import Path

log_text = Path(sys.argv[1]).read_text(errors="ignore")
expected_n = int(sys.argv[2])

def parse_cpulist(text: str) -> set[int]:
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
    return cpus

def parse_mem_policies(text: str) -> list[tuple[str, set[int]]]:
    policies: list[tuple[str, set[int]]] = []
    for tok in text.split(","):
        tok = tok.strip()
        if ":" not in tok:
            continue
        kind, nodes = tok.split(":", 1)
        if kind == "preferred":
            kind = "prefer"
        if kind in ("bind", "prefer", "interleave"):
            policies.append((kind, parse_cpulist(nodes)))
    return policies


plans = {}
verifies = {}
for ln in log_text.splitlines():
    if ln.startswith("bind-plan "):
        kv = dict(re.findall(r"(\w+)=([^\s]+)", ln))
        if "rank" in kv:
            plans[int(kv["rank"])] = kv
    elif ln.startswith("verify "):
        kv = dict(re.findall(r"(\w+)=([^\s]+)", ln))
        if "rank" in kv:
            verifies[int(kv["rank"])] = kv

errors = []
if len(verifies) != expected_n:
    errors.append(f"Expected {expected_n} verify lines, got {len(verifies)}")

seen_cpus: dict[int, int] = {}
for r in range(expected_n):
    v = verifies.get(r)
    if not v:
        errors.append(f"Missing verify output for rank {r}")
        continue
    v_cpus = parse_cpulist(v["cpus"])
    if not v_cpus:
        errors.append(f"Rank {r} has empty Cpus_allowed_list")
    for c in v_cpus:
        if c in seen_cpus:
            errors.append(f"CPU {c} overlaps between rank {seen_cpus[c]} and rank {r}")
        else:
            seen_cpus[c] = r
    p = plans.get(r)
    if p:
        p_cpus = parse_cpulist(p["cpus"])
        if v_cpus != p_cpus:
            errors.append(f"Rank {r} CPU mismatch: planned={p['cpus']} actual={v['cpus']}")
        p_mem = p.get("mem", "none")
        if p_mem != "none":
            planned = parse_mem_policies(p_mem)
            actual = parse_mem_policies(v.get("mem", ""))
            if planned and planned[0] not in actual:
                errors.append(f"Rank {r} memory policy mismatch: planned={p_mem} actual={v.get('mem')}")

if errors:
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: Verified {expected_n} ranks with disjoint CPU masks ({len(seen_cpus)} total logical CPUs) and matching NUMA memory policy.")
PY
}

case "${1:-}" in
  --topo) show_topo ;;
  --preflight) run_preflight ;;
  --log)
    [[ $# -ge 2 ]] || { usage >&2; exit 2; }
    check_log "$2"
    ;;
  --pid)
    [[ $# -ge 2 ]] || { usage >&2; exit 2; }
    check_pid "$2"
    ;;
  -h|--help|"")
    usage
    [[ -n "${1:-}" ]] || exit 2
    ;;
  *)
    printf 'ERROR: Unknown option: %s\n' "$1" >&2
    usage >&2
    exit 2
    ;;
esac
