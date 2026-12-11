#!/usr/bin/env bash
# Host entry: validate short updates, then train and evaluate with the official AMP configuration.
set -euo pipefail
NAME=EmbodiedAI.Humanoid-AMP-isaac-sim
: "${WORKROOT:?Set WORKROOT to the independent workspace used by setup}"
CONTAINER=${CONTAINER:-embodiedai-humanoid-amp-isaac-sim}
: "${PPU:?Explicitly set PPU to an idle host card index; there is no default}"
CONTAINER_PPU=${CONTAINER_PPU:-0}
MODE=${MODE:-effect}
RUN_NAME=${RUN_NAME:-amp_$(date -u +%Y%m%dT%H%M%S)}
NUM_ENVS=${NUM_ENVS:-4096}
TRAIN_STEPS=${TRAIN_STEPS:-80000}
SEED=${SEED:-42}
TIMEOUT=${TIMEOUT:-14400}
MODEL_ROOT=${MODEL_ROOT:-/cpfs/models/$NAME/$(basename "$WORKROOT")/$RUN_NAME}
[[ "$PPU" =~ ^(0|[1-9][0-9]*)$ && "$CONTAINER_PPU" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'FAIL: PPU / CONTAINER_PPU must be non-negative integers' >&2; exit 1; }
[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo 'FAIL: Invalid RUN_NAME' >&2; exit 1; }
[[ "$WORKROOT" = /* && "$WORKROOT" != / && "$WORKROOT" != *[[:space:]]* ]] || { echo 'FAIL: WORKROOT must be an independent absolute path without whitespace' >&2; exit 1; }
[[ "$MODE" == verify || "$MODE" == effect ]] || { echo 'FAIL: MODE must be verify or effect' >&2; exit 1; }
[[ "${OMNI_KIT_ACCEPT_EULA:-}" =~ ^(yes|y|1)$ ]] || { echo 'FAIL: Confirm the Kit EULA and explicitly set OMNI_KIT_ACCEPT_EULA=yes' >&2; exit 1; }
TARGET_UUID=$(ppu-smi -i "$PPU" --query-ppu=uuid --format=csv,noheader)
ACTUAL_UUID=$(docker exec "$CONTAINER" ppu-smi -i "$CONTAINER_PPU" --query-ppu=uuid --format=csv,noheader)
[[ "$TARGET_UUID" =~ ^(GPU|PPU)-[0-9a-fA-F-]+$ && "$TARGET_UUID" == "$ACTUAL_UUID" ]] || { echo 'FAIL: Container index does not match the host target UUID, or the UUID is invalid' >&2; exit 1; }
SRC=/opt/$NAME
docker exec "$CONTAINER" test -f "$WORKROOT/ppu_work/physx_amp_20261120/customer/env.sh" \
    || { echo 'FAIL: Complete setup with the corresponding new image first' >&2; exit 1; }
COMMON=(docker exec -e ROOT="$WORKROOT" -e MODEL_ROOT="$MODEL_ROOT" \
    -e OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" -w "$SRC" "$CONTAINER" python3)
DEVICE=(--ppu "$CONTAINER_PPU" --ppu-uuid "$TARGET_UUID")
if [[ "$MODE" == verify ]]; then
    exec "${COMMON[@]}" run_customer_scene_b.py "${DEVICE[@]}" --out "$WORKROOT/runs/$RUN_NAME/verify"
fi
if [[ -z ${GATE_SUMMARY:-} ]]; then
    GATE_SUMMARY=$WORKROOT/runs/$RUN_NAME/verify/summary.json
    "${COMMON[@]}" run_customer_scene_b.py "${DEVICE[@]}" --out "$WORKROOT/runs/$RUN_NAME/verify"
fi
# The effect entry also checks the same-ROOT gate, script SHA, idle device, and library identity.
exec "${COMMON[@]}" run_customer_amp_effect.py "${DEVICE[@]}" \
    --gate-summary "$GATE_SUMMARY" --out "$WORKROOT/runs/$RUN_NAME/effect" \
    --num-envs "$NUM_ENVS" --train-steps "$TRAIN_STEPS" --seed "$SEED" \
    --eval-num-envs "${EVAL_NUM_ENVS:-16}" --eval-steps "${EVAL_STEPS:-300}" \
    --eval-seeds 1001 1002 1003 --timeout "$TIMEOUT"
