#!/usr/bin/env bash
#
# Static reference NUMA-local dual-CCD wrapper (optional alternative to
# numa_wrapper_auto.sh for fixed homogeneous clusters).
#
# Reference host topology (dual-socket AMD EPYC 9A75, 128 physical cores /
# 256 logical CPUs, 8x ZW-M890P with physical device order 0..7):
#   NUMA 1 (CPUs 64-127, 192-255) -> PPU 0..3 (ranks 0..3)
#   NUMA 0 (CPUs  0-63,  128-191) -> PPU 4..7 (ranks 4..7)
#
# Always verify PCI/NUMA/CCD/SMT topology before using a static map on a new
# machine, or use numa_wrapper_auto.sh to detect the topology automatically.
#
# Usage:
#   torchrun --no-python ... ./numa_wrapper_static.sh python3 -u train.py ...
#
# Environment:
#   LOCAL_RANK        Worker local rank 0..7 set by torchrun (required)
#   NUMA_OMP_THREADS  Override OMP_NUM_THREADS (takes precedence)
#   OMP_NUM_THREADS   OpenMP thread count (default: 16)
set -euo pipefail

case "${LOCAL_RANK-}" in
  [0-7]) r=$LOCAL_RANK ;;
  *) printf 'ERROR: Invalid LOCAL_RANK: %s\n' "${LOCAL_RANK-unset}" >&2; exit 2 ;;
esac

cpu_map=(
  '64-79,192-207' '80-95,208-223' '96-111,224-239' '112-127,240-255'
  '0-15,128-143' '16-31,144-159' '32-47,160-175' '48-63,176-191'
)
numa_map=(1 1 1 1 0 0 0 0)

export OMP_NUM_THREADS="${NUMA_OMP_THREADS:-${OMP_NUM_THREADS:-16}}"
unset OMP_PLACES OMP_PROC_BIND

printf 'bind-plan rank=%s pid=%s cpus=%s numa=%s omp=%s\n' \
  "$r" "$$" "${cpu_map[$r]}" "${numa_map[$r]}" "$OMP_NUM_THREADS" >&2

exec numactl --physcpubind="${cpu_map[$r]}" --membind="${numa_map[$r]}" "$@"
