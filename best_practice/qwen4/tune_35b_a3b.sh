#!/usr/bin/env bash
# Qwen4-35B-A3B, BF16, no MTP. Run once per node.
set -euo pipefail

NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TP="${TP:-1}"
PP="${PP:-1}"
CP="${CP:-1}"
MBS="${MBS:-1}"
SEQ_LEN="${SEQ_LEN:-4096}"
TRAIN_ITERS="${TRAIN_ITERS:-${ITERS:-5}}"
BENCH_MODE="${BENCH_MODE:-1}"
OUTPUT_DIR="${OUTPUT_DIR:-./qwen4_runs}"

# Keep GBS at 512 for the two reference layouts.
case "$NNODES" in
    1) EP="${EP:-8}";  GA="${GA:-64}"; MOE_BACKEND="${MOE_BACKEND:-megamoe}" ;;
    2) EP="${EP:-16}"; GA="${GA:-32}"; MOE_BACKEND="${MOE_BACKEND:-deepep}" ;;
    *) echo "Expected NNODES=1 or 2" >&2; exit 2 ;;
esac

source "$(dirname "${BASH_SOURCE[0]}")/internal/common.sh"
run_megatron "$@"
