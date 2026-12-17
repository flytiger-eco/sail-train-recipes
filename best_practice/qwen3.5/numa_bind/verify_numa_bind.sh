#!/usr/bin/env bash
#
# Verification helper for PPU NUMA CPU/memory binding.
#
# Modes:
#   1. Pre-flight binding check (no model loaded, ~2s, validates all NPROC ranks):
#        bash verify_numa_bind.sh --preflight
#        NPROC_PER_NODE=8 WRAPPER=./numa_wrapper_auto.sh bash verify_numa_bind.sh --preflight
#
#   2. Runtime worker check (inspects live training PIDs parsed from train.log):
#        bash verify_numa_bind.sh --log /path/to/sft.XXXXXX/train.log
#
#   3. Single PID detailed check:
#        bash verify_numa_bind.sh --pid <WORKER_PID>
#
# Environment (all overridable):
#   WRAPPER         Binding wrapper executable for --preflight (default: ./numa_wrapper_auto.sh)
#   NPROC_PER_NODE  Number of local workers for --preflight (default: 8)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"
WRAPPER="${WRAPPER:-${SCRIPT_DIR}/numa_wrapper_auto.sh}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

usage() {
  cat <<'EOF'
Usage:
  verify_numa_bind.sh --preflight
  verify_numa_bind.sh --log <train.log>
  verify_numa_bind.sh --pid <worker_pid>
EOF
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
  awk '$2 ~ /^bind:/ {print $2}' "/proc/${pid}/numa_maps" | sort -u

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
    mem_bind=$(awk '$2 ~ /^bind:/ {print $2}' "/proc/${pid}/numa_maps" | sort -u | paste -sd, -)
    task_cpus=$(for s in /proc/"${pid}"/task/*/status; do [[ -r "$s" ]] || continue; awk '/^Cpus_allowed_list:/ {print $2}' "$s"; done | sort -u | paste -sd';' -)
    child_cpus=$(for c in $(ps -o pid= --ppid "$pid" || true); do [[ -r "/proc/${c}/status" ]] || continue; awk '/^Cpus_allowed_list:/ {print $2}' "/proc/${c}/status"; done | sort -u | paste -sd';' -)
    printf 'rank=%s pid=%s main=%s mem=%s tasks=[%s] children=[%s]\n' \
      "$rank" "$pid" "$main_cpus" "${mem_bind:-none}" "${task_cpus:-none}" "${child_cpus:-none}"
  done <<< "$lines"
}

run_preflight() {
  [[ -x "$WRAPPER" ]] || { printf 'ERROR: Wrapper is not executable: %s\n' "$WRAPPER" >&2; exit 2; }
  torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
    --no-python "$WRAPPER" bash -ec '
      cpus=$(awk "/^Cpus_allowed_list:/ {print \$2}" /proc/self/status)
      mem=$(awk "\$2 ~ /^bind:/ {print \$2}" /proc/self/numa_maps | sort -u | paste -sd, -)
      printf "verify rank=%s cpus=%s mem=%s omp=%s\n" "$LOCAL_RANK" "$cpus" "${mem:-none}" "$OMP_NUM_THREADS"
    '
}

case "${1:-}" in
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
