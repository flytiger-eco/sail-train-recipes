#!/usr/bin/env bash
# 四个dense tune脚本共用的配置，保留原入口与逻辑batch语义。
GLOBAL_BATCH_PACKING="${GLOBAL_BATCH_PACKING:-0}"
DYNAMIC_CP="${DYNAMIC_CP:-0}"
MIN_DYNAMIC_CP="${MIN_DYNAMIC_CP:-1}"
MAX_SEQLEN_PER_RANK="${MAX_SEQLEN_PER_RANK:-$((SEQ_LEN / CP))}"
FSDP="${FSDP:-1}"
FSDP_SHARDING_STRATEGY="${FSDP_SHARDING_STRATEGY:-optim_grads}"
GRAD_OVERLAP="${GRAD_OVERLAP:-1}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
CONFIG_CHECK="${CONFIG_CHECK:-0}"
PRINT_COMMAND_ONLY="${PRINT_COMMAND_ONLY:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

for flag in GLOBAL_BATCH_PACKING DYNAMIC_CP FSDP GRAD_OVERLAP CONFIG_CHECK PRINT_COMMAND_ONLY; do
    if [[ "${!flag}" != 0 && "${!flag}" != 1 ]]; then
        echo "$flag必须为0或1" >&2
        exit 2
    fi
done
if [[ "$DYNAMIC_CP" == 1 ]]; then
    GLOBAL_BATCH_PACKING=1
fi
if [[ "$GLOBAL_BATCH_PACKING" == 1 && ( "$TP" != 1 || "$PP" != 1 ) ]]; then
    if [[ "${MODEL_SIZE:-}" != 27b || "$DYNAMIC_CP" != 1 || "$TP:$PP:$CP" != 2:1:1 ||
          "$FSDP:$FSDP_SHARDING_STRATEGY:$GRAD_OVERLAP" != 1:optim_grads:1 ]] || (( NPROC * NNODES != 16 )); then
        echo "Global VLM packing supports TP1/PP1 or the 16-device 27B TP2/DP8 ZeRO-2 recipe." >&2
        exit 2
    fi
fi
if [[ "$GLOBAL_BATCH_PACKING" == 1 && "$FSDP" == 1 ]]; then
    if [[ "$FSDP_SHARDING_STRATEGY" == optim_grads_params ]]; then
        if [[ "${MODEL_SIZE:-}:$DYNAMIC_CP:$TP:$PP:$CP" != 27b:1:1:1:1 ]] || (( NPROC * NNODES != 16 )); then
            echo "Packed ZeRO-3 requires 27B Dynamic CP, TP1/PP1/CP1 and 16 devices." >&2
            exit 2
        fi
    elif [[ "$FSDP_SHARDING_STRATEGY" != optim_grads ]]; then
        echo "Global packing requires ZeRO-2 or the 27B ZeRO-3 profile." >&2
        exit 2
    fi
    if [[ "$GRAD_OVERLAP" != 1 ]]; then
        echo "Global packing with FSDP requires GRAD_OVERLAP=1." >&2
        exit 2
    fi
fi
case "$FSDP_SHARDING_STRATEGY" in
    no_shard|optim|optim_grads|optim_grads_params) ;;
    *) echo "未知FSDP_SHARDING_STRATEGY：$FSDP_SHARDING_STRATEGY" >&2; exit 2 ;;
esac

VARLEN_PARALLEL_ARGS=()
[[ "$GLOBAL_BATCH_PACKING" == 1 ]] && VARLEN_PARALLEL_ARGS+=(--enable-global-batch-packing)
[[ "$DYNAMIC_CP" == 1 ]] && VARLEN_PARALLEL_ARGS+=(--dynamic-cp)
if [[ "$GLOBAL_BATCH_PACKING" == 1 ]]; then
    VARLEN_PARALLEL_ARGS+=(--min-dynamic-cp "$MIN_DYNAMIC_CP" --max-seqlen-per-rank "$MAX_SEQLEN_PER_RANK")
fi
[[ "$FSDP" == 1 ]] && VARLEN_PARALLEL_ARGS+=(--enable-fsdp --fsdp-sharding-strategy "$FSDP_SHARDING_STRATEGY")
[[ "$GRAD_OVERLAP" == 1 ]] && VARLEN_PARALLEL_ARGS+=(--enable-grad-overlap)
[[ -n "$RESUME_CHECKPOINT" ]] && VARLEN_PARALLEL_ARGS+=(--resume-checkpoint "$RESUME_CHECKPOINT")
[[ "$CONFIG_CHECK" == 1 ]] && VARLEN_PARALLEL_ARGS+=(--config-check)
if [[ "$FSDP" == 1 ]]; then
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-8}"
    if [[ "$CUDA_DEVICE_MAX_CONNECTIONS" == 1 ]]; then
        echo "FSDP要求CUDA_DEVICE_MAX_CONNECTIONS>1。" >&2
        exit 2
    fi
else
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
fi
PARALLEL_TAG="gbp${GLOBAL_BATCH_PACKING}_dcp${DYNAMIC_CP}_fsdp${FSDP}"
[[ "$FSDP" == 1 ]] && PARALLEL_TAG+="_${FSDP_SHARDING_STRATEGY}"

validate_varlen_gbs() {
    local gbs="$1" dp="$2" physical_mbs="$3"
    # Global packing feeds one pack per replica, regardless of the logical MBS.
    if [[ "$GLOBAL_BATCH_PACKING" == 1 ]]; then
        physical_mbs=1
    fi
    if [[ ! "$gbs" =~ ^[1-9][0-9]*$ ]] ||
        (( dp < 1 || physical_mbs < 1 || gbs % (dp * physical_mbs) != 0 )); then
        echo "GBS=$gbs must be a positive multiple of DP ($dp) * physical MBS ($physical_mbs)." >&2
        return 2
    fi
}

validate_varlen_extra_args() {
    local arg
    for arg in "$@"; do
        case "$arg" in
            --enable-fsdp|--fsdp-sharding-strategy|--enable-grad-overlap|--dynamic-cp|--enable-global-batch-packing|--gbs|--tp|--pp|--cp|--mbs|--ga|--min-dynamic-cp|--max-seqlen-per-rank|--resume-checkpoint|--config-check|--enable-fsdp=*|--fsdp-sharding-strategy=*|--gbs=*|--tp=*|--pp=*|--cp=*|--mbs=*|--ga=*)
                echo "EXTRA_ARGS中的$arg与显式配置重复；请使用对应环境变量。" >&2
                return 2
                ;;
        esac
    done
}
