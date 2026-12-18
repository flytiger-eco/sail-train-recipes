#!/usr/bin/env bash
# Run the official SuperMimic train.py without cross-card comparisons or acceptance grading.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
WORKROOT=${WORKROOT:-$REPO_ROOT/EmbodiedAI.SuperMimic-HybridRobotics_workspace}
CONTAINER=${CONTAINER:-embodiedai-supermimic-hybridrobotics}
GPU=${GPU:-0}
VENV=${VENV:-$WORKROOT/venv}
NUM_ENVS=${NUM_ENVS:-4096}
# Preserve the historical budget of five thousand sampling iterations.
BASELINE_ITERS=$((5 * 1000))
MAX_ITERS=${MAX_ITERS:-baseline}
if [[ "$MAX_ITERS" == baseline ]]; then MAX_ITERS=$BASELINE_ITERS; fi
RUN_NAME=${RUN_NAME:-g1_${NUM_ENVS}_${MAX_ITERS}}
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "FAIL: GPU must be a single nonnegative index" >&2; exit 1; }
for key in NUM_ENVS MAX_ITERS; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: $key must be a positive integer" >&2; exit 1; }
done
SAVE_INTERVAL=${SAVE_INTERVAL:-$((MAX_ITERS > 1 ? MAX_ITERS - 1 : 1))}
[[ "$SAVE_INTERVAL" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: SAVE_INTERVAL must be a positive integer" >&2; exit 1; }

task=(SuperMimic-GenCoord-G1)
if [[ -n ${SUPERMIMIC_ENV_SEED:-} ]]; then
    [[ "$SUPERMIMIC_ENV_SEED" =~ ^[0-9]+$ ]] || { echo "Invalid SUPERMIMIC_ENV_SEED" >&2; exit 1; }
    task+=(--env.seed "$SUPERMIMIC_ENV_SEED")
fi

WORK=$WORKROOT/ppu_work
SCOPE=${SCOPE:-$WORK/customer_scope}

# Check container paths first to prevent OCI chdir errors with old images or custom workspaces.
docker exec "$CONTAINER" test -f "$SCOPE/supermimic/src/supermimic/scripts/train.py" \
  || { echo "FAIL: training sources missing: $SCOPE/supermimic; run matching setup or set SCOPE explicitly" >&2; exit 1; }
docker exec "$CONTAINER" test -x "$VENV/bin/python" \
  || { echo "FAIL: training environment missing: $VENV; run setup first" >&2; exit 1; }
docker exec "$CONTAINER" test -f "$WORK/EmbodiedAI.SuperMimic-HybridRobotics/stand_motion.npz" \
  || { echo "FAIL: motion input missing; run setup first" >&2; exit 1; }

# Setup supplies sources and overlays; no user-provided module search path is needed.
exec docker exec \
  -e CUDA_VISIBLE_DEVICES="$GPU" \
  -e TORCHDYNAMO_DISABLE=1 \
  -e WANDB_MODE=offline \
  -e PYTHONPATH="$SCOPE/mjlab_research/src:$SCOPE/supermimic/src:$WORK/EmbodiedAI.SuperMimic-HybridRobotics/overlays_mjlab" \
  -w "$SCOPE/supermimic" \
  "$CONTAINER" "$VENV/bin/python" \
  src/supermimic/scripts/train.py "${task[@]}" \
  --motion-file "$WORK/EmbodiedAI.SuperMimic-HybridRobotics/stand_motion.npz" \
  --num-envs "$NUM_ENVS" \
  --runner.max-iterations "$MAX_ITERS" \
  --runner.save-interval "$SAVE_INTERVAL" \
  --runner.run_name "$RUN_NAME"
