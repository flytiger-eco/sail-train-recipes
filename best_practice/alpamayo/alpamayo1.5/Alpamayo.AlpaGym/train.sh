#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the Alpamayo 1.5 checkpoint directory}"
: "${PROCESSOR_DIR:?Set PROCESSOR_DIR to the checked Qwen processor directory}"
: "${SCENE_DIR:?Set SCENE_DIR to the 26.10_release directory}"
IMAGE=${IMAGE:-alpamayo-alpagym:m890}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/outputs/alpagym-$(date -u +%Y%m%dT%H%M%SZ)"}
[[ -d "$MODEL_DIR" && -d "$SCENE_DIR" && -d "$PROCESSOR_DIR" ]]
args=(--rm --label "owner=${USER:-$(id -un)}" --shm-size 96g --ulimit memlock=-1 --ulimit stack=67108864)
case "${1:-}" in
  --prepare-only) args+=(--network none) ;;
  "") args+=(--pid host)
      for device in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu{0..7}; do
        [[ -c "$device" ]] || { echo "Missing $device" >&2; exit 1; }
        args+=(--device "$device")
      done ;;
  *) echo "Usage: $0 [--prepare-only]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]]
mkdir -p "$OUTPUT_DIR"
[[ ! -e "$OUTPUT_DIR/job" ]] || { echo "Choose a fresh OUTPUT_DIR" >&2; exit 1; }
exec docker run "${args[@]}" \
    --mount "type=bind,src=$(cd "$MODEL_DIR" && pwd -P),dst=/assets/model,readonly" \
    --mount "type=bind,src=$(cd "$PROCESSOR_DIR" && pwd -P),dst=/assets/processor,readonly" \
    --mount "type=bind,src=$(cd "$SCENE_DIR" && pwd -P),dst=/assets/scenes,readonly" \
    --mount "type=bind,src=$(cd "$OUTPUT_DIR" && pwd -P),dst=/opt/alpagym/sources/runtime/recipe_runs" \
    "$IMAGE" --steps "${STEPS:-2}" --seed "${SEED:-1234}" "$@"
