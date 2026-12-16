#!/usr/bin/env bash
# Shared command assembly for the modular Qwen4 recipes.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/ppu_env.sh"
source "$HERE/qwen_model_template.sh"
source "$HERE/parallel_template.sh"
source "$HERE/training_template.sh"
source "$HERE/upstream_optimizations.sh"
source "$HERE/sail_optimizations.sh"

die() { echo "$*" >&2; exit 2; }

run_megatron() {
    local name
    [[ $# == 0 ]] || die "Use the environment settings described in README.md"
    for name in NPROC_PER_NODE TP EP PP CP MBS GA SEQ_LEN TRAIN_ITERS; do
        [[ ${!name} =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer"
    done
    TUNE_DRY_RUN="${TUNE_DRY_RUN:-0}"
    [[ $TUNE_DRY_RUN == 0 || $TUNE_DRY_RUN == 1 ]] || die "TUNE_DRY_RUN must be 0 or 1"

    build_model_args
    build_parallel_args
    build_training_args
    apply_upstream_optimizations
    apply_sail_optimizations
    local cmd=(python -m torch.distributed.run "${LAUNCH_ARGS[@]}" pretrain_hybrid.py
               "${MODEL_ARGS[@]}" "${PARALLEL_ARGS[@]}" "${TRAINING_ARGS[@]}" "${OPTIMIZATION_ARGS[@]}")
    printf 'DP=%s GA=%s GBS=%s MOE_BACKEND=%s QSA_BACKEND=%s ENGRAM_LOOKUP=%s CE_IMPL=%s FUSE_WGRAD=%s GDN_SPLIT_GEMM=%s\n' \
        "$DP" "$GA" "$GBS" "$MOE_BACKEND" "$QSA_BACKEND" "$ENGRAM_LOOKUP" "$CE_IMPL" "$FUSE_WGRAD" "$GDN_SPLIT_GEMM"
    if [[ $TUNE_DRY_RUN == 1 ]]; then
        printf 'TUNE_DRY_RUN_CMD:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
        return
    fi

    local run_dir="$OUTPUT_DIR/${MOE_BACKEND}_ep${EP}_s${SEQ_LEN}_gbs${GBS}"
    mkdir -p "$run_dir"
    run_dir="$(cd "$run_dir" && pwd)"
    check_megatron_checkout "$QSA_BACKEND"
    cd "$MEGATRON_LM_PATH"
    "${cmd[@]}" 2>&1 | tee "$run_dir/train_node${NODE_RANK}.log"
}
