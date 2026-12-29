#!/usr/bin/env bash
#
# Training-loop template for the Megatron-LM-for-sail launchers.
#
# Owns optimizer/schedule/precision, logging, recompute and checkpoint flags
# plus the TE CUDA-graph switch. Sourced by common.sh.

training_args() {
    TRAINING_ARGS=(
        --micro-batch-size "$MBS"
        --global-batch-size "$GBS"
        --adam-beta1 0.9
        --adam-beta2 0.95
        --lr "$LR"
        --min-lr "$MIN_LR"
        --lr-decay-style cosine
        --lr-warmup-iters "$LR_WARMUP_ITERS"
        --lr-decay-iters "$LR_DECAY_ITERS"
        --weight-decay "$WEIGHT_DECAY"
        --clip-grad 1.0
        --bf16
        --use-mcore-models
        --transformer-impl transformer_engine
        --enable-experimental
        --manual-gc
        --manual-gc-interval "$MANUAL_GC_INTERVAL"
        --use-flash-attn
    )
    if [[ "$CALCULATE_PER_TOKEN_LOSS" == 1 ]]; then
        TRAINING_ARGS+=( --calculate-per-token-loss )
    fi
    if (( MTP_NUM_LAYERS > 0 )); then
        TRAINING_ARGS+=(
            --mtp-num-layers "$MTP_NUM_LAYERS"
            --mtp-loss-scaling-factor 0.1
        )
    fi
    LOGGING_ARGS=(
        --eval-interval "$EVAL_INTERVAL"
        --eval-iters "$EVAL_ITERS"
        --log-throughput
        --log-timers-to-tensorboard
    )
    (( LOG_PARAMS_NORM == 1 )) && LOGGING_ARGS+=( --log-params-norm )
    if (( SAVE_CHECKPOINT == 1 )); then
        LOGGING_ARGS+=(
            --save-interval "$SAVE_INTERVAL"
            --save "${OUTPUT_DIR}/${RUN_TAG:-run}"
        )
    fi

    RECOMPUTE_ARGS=()
    local recompute_mode="${RECOMPUTE_MODE:-}"
    [[ -n "$recompute_mode" ]] || { if (( RECOMPUTE == 1 )); then recompute_mode=full; else recompute_mode=none; fi; }
    if [[ "$recompute_mode" == "full" ]]; then
        RECOMPUTE_ARGS=(
            --recompute-granularity full
            --recompute-method uniform
            --recompute-num-layers 1
        )
    elif [[ "$recompute_mode" == block ]]; then
        if [[ ! "${RECOMPUTE_NUM_LAYERS:-}" =~ ^[1-9][0-9]*$ ]] ||
           (( RECOMPUTE_NUM_LAYERS > NUM_LAYERS )); then
            echo "block recompute needs RECOMPUTE_NUM_LAYERS between 1 and $NUM_LAYERS" >&2
            return 2
        fi
        RECOMPUTE_ARGS=(
            --recompute-granularity full
            --recompute-method block
            --recompute-num-layers "$RECOMPUTE_NUM_LAYERS"
        )
    elif [[ "$recompute_mode" == "selective" ]]; then
        local -a modules
        IFS=',' read -r -a modules <<< "${RECOMPUTE_MODULES:-moe_act,layernorm,shared_experts}"
        RECOMPUTE_ARGS=( --recompute-granularity selective --recompute-modules "${modules[@]}" )
    elif [[ "$recompute_mode" != "none" ]]; then
        echo "RECOMPUTE_MODE must be none, selective, block or full" >&2
        return 2
    fi
    (( RECOMPUTE_VISION == 1 )) && RECOMPUTE_ARGS+=( --recompute-vision )

    CKPT_ARGS=()
    if [[ -n "$CKPT_LOAD" ]]; then
        CKPT_ARGS+=( --load "$CKPT_LOAD" )
        if (( CKPT_RESUME == 0 )); then
            CKPT_ARGS+=( --finetune --no-load-optim --no-load-rng )
        fi
        [[ -n "$CKPT_FORMAT" ]] && CKPT_ARGS+=( --ckpt-format "$CKPT_FORMAT" )
        (( CKPT_OVERRIDE_SCHEDULER == 1 )) && CKPT_ARGS+=( --override-opt-param-scheduler )
    fi
    return 0
}
