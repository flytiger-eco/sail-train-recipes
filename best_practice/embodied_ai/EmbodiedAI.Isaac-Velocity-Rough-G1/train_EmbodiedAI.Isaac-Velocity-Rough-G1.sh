#!/usr/bin/env bash
# Host-side entry point for the official G1 PPO configuration on one selected GPU.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
NAME=EmbodiedAI.Isaac-Velocity-Rough-G1
WORKROOT=${WORKROOT:-$REPO_ROOT/${NAME}_workspace}
CONTAINER=${CONTAINER:-embodiedai-isaac-velocity-rough-g1}
GPU=${GPU:-6}
NUM_ENVS=${NUM_ENVS:-4096}
MAX_ITERS=${MAX_ITERS:-16}
if [[ "$MAX_ITERS" == baseline ]]; then MAX_ITERS=-1; fi
RUN_NAME=${RUN_NAME:-g1_$(date +%Y%m%d_%H%M%S)}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/cpfs/models/$NAME}
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "FAIL: GPU must be a nonnegative physical device index" >&2; exit 1; }
[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "FAIL: invalid RUN_NAME" >&2; exit 1; }
docker exec "$CONTAINER" test -x "$WORKROOT/venv/bin/python" \
    || { echo "FAIL: training environment missing; run setup first" >&2; exit 1; }
docker exec "$CONTAINER" test -f "$WORKROOT/train.py" \
    || { echo "FAIL: training entry point missing; run matching setup first" >&2; exit 1; }
ARGS=(--root "$WORKROOT" --out "$WORKROOT/runs/$RUN_NAME" --checkpoints "$CHECKPOINT_ROOT/$RUN_NAME"
      --gpu "$GPU" --num-envs "$NUM_ENVS" --iters "$MAX_ITERS" --seed "${SEED:-42}" --timeout "${TIMEOUT:-28800}")
case "${MESH_QUERY:-0}" in
    0) ;;
    1) ARGS+=(--mesh-query) ;;
    *) echo "FAIL: MESH_QUERY must be 0 or 1" >&2; exit 1 ;;
esac
case "${SPARSE_INERTIA:-0}" in
    0) ;;
    1) ARGS+=(--sparse-inertia) ;;
    *) echo "FAIL: SPARSE_INERTIA must be 0 or 1" >&2; exit 1 ;;
esac
case "${COMPACT_BUFFERS:-0}" in
    0) ;;
    1) ARGS+=(--compact-buffers) ;;
    *) echo "FAIL: COMPACT_BUFFERS must be 0 or 1" >&2; exit 1 ;;
esac
[[ -z ${ROBOT_USD:-} ]] || ARGS+=(--robot-usd "$ROBOT_USD")
[[ -z ${RESUME:-} ]] || ARGS+=(--resume "$RESUME")
exec docker exec -e OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-}" "$CONTAINER" \
    "$WORKROOT/venv/bin/python" "$WORKROOT/train.py" "${ARGS[@]}"
