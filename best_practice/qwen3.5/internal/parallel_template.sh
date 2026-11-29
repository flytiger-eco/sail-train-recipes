#!/usr/bin/env bash
#
# Parallel-layout template for the Megatron-LM-for-sail launchers.
#
# Validates rank grids and assembles Megatron parallel and FSDP arguments.

# The dev launchers accept colocated component layouts. Convert the language
# layout to the CLI's single rank grid.
apply_legacy_component() {
    local name="$1" spec="$2" item key value
    local tp=1 cp=1 pp=1 ep=1 etp=1 dp=0 rank_offset=0
    local -a fields
    case "$spec" in
        "$name="*) ;;
        *) echo "expected ${name}=tp=N,...,dp=N in $spec" >&2; return 2 ;;
    esac
    IFS=, read -r -a fields <<< "${spec#*=}"
    for item in ${fields[@]+"${fields[@]}"}; do
        key="${item%%=*}"
        value="${item#*=}"
        case "$key" in
            tp|cp|pp|ep|etp|dp|rank_offset) ;;
            *) echo "unknown $name layout field: $key" >&2; return 2 ;;
        esac
        if [[ ! "$value" =~ ^[0-9]+$ ]]; then
            echo "$name layout requires an integer for $key" >&2
            return 2
        fi
        printf -v "$key" '%d' "$(( 10#$value ))"
    done
    if (( tp < 1 || cp < 1 || pp < 1 || ep < 1 || etp < 1 || dp < 1 || rank_offset != 0 )); then
        echo "$name layout requires positive degrees, explicit dp, and rank_offset=0" >&2
        return 2
    fi
    if [[ "$name" == language ]]; then
        if (( tp * cp * pp * dp != NPROC * NNODES )); then
            echo "BEST_LANG must cover the launcher world size" >&2
            return 2
        fi
        TP="$tp"; CP="$cp"; PP="$pp"; EP="$ep"; ETP="$etp"
    elif (( NUM_IMAGES > 0 && DISABLE_VISION_ENCODER_OVERRIDE == 0 )); then
        local vision_cp=1
        (( ENABLE_VISION_CP == 1 )) && vision_cp="$CP"
        if (( tp != TP || cp != vision_cp || pp != 1 || ep != 1 || etp != 1 ||
              tp * cp * dp != NPROC * NNODES )); then
            echo "BEST_IMG does not match the CLI's colocated vision layout" >&2
            return 2
        fi
    fi
    return 0
}

# parallel_validate: size the data-parallel axis, check the layout, apply the
# FSDP/PP rule.
parallel_validate() {
    WORLD=$(( NPROC * NNODES ))
    PAR=$(( TP * PP * CP ))
    if (( WORLD % PAR != 0 )); then
        echo "world size ${WORLD} (${NNODES} nodes x ${NPROC}) is not divisible by TP*PP*CP=${PAR}" >&2
        return 2
    fi
    DP=$(( WORLD / PAR ))
    if (( NUM_EXPERTS > 0 )); then
        # Megatron builds the expert rank grid with ETP rather than attention TP or CP.
        local expert_parallel_size=$(( ETP * EP * PP ))
        if (( expert_parallel_size <= 0 || WORLD % expert_parallel_size != 0 )); then
            echo "world size ${WORLD} is not divisible by ETP*EP*PP=${expert_parallel_size}" >&2
            return 2
        fi
    elif (( EP > 1 )); then
        echo "MODEL_VARIANT=${MODEL_VARIANT} has NUM_EXPERTS=0 (dense) but EP=${EP}; set EP=1" >&2
        return 2
    fi
    # global batch = micro batch x accumulation x data parallel replicas
    GBS="${GBS:-$(( MBS * GA * DP ))}"

    # FSDP and PP are mutually exclusive on Megatron's standard path.
    # Downgrading an explicit USE_FSDP=1 would drop the FSDP flags, so the run
    # would no longer be the configuration the caller asked to validate; fail
    # instead. The implicit default is still downgraded so plain PP runs work
    # out of the box.
    if (( PP > 1 )) && (( USE_FSDP == 1 )); then
        if [[ -n "$USE_FSDP_WAS_SET" ]]; then
            echo "USE_FSDP=1 was explicitly requested with PP=${PP} > 1." >&2
            echo "FSDP and PP are mutually exclusive on the standard path; set USE_FSDP=0 to run with PP>1." >&2
            return 1
        fi
        echo "PP=${PP} > 1 -> defaulting USE_FSDP=0"
        USE_FSDP=0
    fi
    return 0
}

# parallel_args: build PARALLEL_ARGS and FSDP_ARGS.
parallel_args() {
    PARALLEL_ARGS=(
        --tensor-model-parallel-size "$TP"
        --pipeline-model-parallel-size "$PP"
        --expert-model-parallel-size "$EP"
        --expert-tensor-parallel-size "$ETP"
        --context-parallel-size "$CP"
        --cp-comm-type "$CP_COMM_TYPE"
        --use-distributed-optimizer
    )
    [[ "${ENABLE_SP:-1}" == 1 ]] && PARALLEL_ARGS+=( --sequence-parallel )
    if (( ENABLE_GRAD_OVERLAP == 1 )); then
        PARALLEL_ARGS+=( --overlap-grad-reduce --overlap-param-gather )
    fi
    if [[ "$CALCULATE_PER_TOKEN_LOSS" == 0 && "${DDP_AVERAGE_IN_COLLECTIVE:-1}" == 1 ]]; then
        PARALLEL_ARGS+=( --ddp-average-in-collective )
    fi
    if [[ -n "${NCCL_COMMUNICATOR_CONFIG_PATH:-}" ]]; then
        PARALLEL_ARGS+=( --nccl-communicator-config-path "$NCCL_COMMUNICATOR_CONFIG_PATH" )
    fi
    if [[ "${ENABLE_COPY_ENGINE:-0}" == "1" ]]; then
        PARALLEL_ARGS+=( --use-nccl-ub )
    fi
    FSDP_ARGS=()
    if (( USE_FSDP == 1 )); then
        # The legacy --grad-reduce-in-fp32 flag does not reach the FSDP
        # precision policy; FP32 accumulation is requested through the FSDP
        # dtype knob instead.
        FSDP_ARGS=(
            --use-megatron-fsdp
            --data-parallel-sharding-strategy optim_grads_params
            --init-model-with-meta-device
            --use-distributed-optimizer
            --ckpt-format fsdp_dtensor
            --megatron-fsdp-main-grads-dtype fp32
        )
    fi
}
