#!/usr/bin/env bash
# Optional SAIL MCore and PPU additions to upstream_optimizations.sh.
# Sourcing this file has no side effects; comment out apply_sail_optimizations
# in common.sh to keep only the upstream optimization policy.

apply_sail_optimizations() {
    OPTIMIZATION_DEFAULTS=sail_optimization_defaults
    OPTIMIZATION_ENV=sail_optimization_env
    OPTIMIZATION_ARGS_BUILDER=sail_optimization_args
    QWEN35_RUNTIME=sail
    ENTRYPOINT="${ENTRYPOINT_OVERRIDE:-${_HERE}/../pretrain_qwen35.py}"
    MODEL_RUNTIME_DEFAULTS=:
    QWEN35_IMPLEMENTATION="${QWEN35_IMPLEMENTATION:-sail}"
    if [[ "$MODEL_VARIANT" == 35b_a3b ]]; then
        COPY_ENGINE_WRAPPER=1
        CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-fla}"
    elif [[ "$MODEL_VARIANT" == 122b_a10b && "${ENABLE_VISION_OFFLOAD:-0}" == 1 ]]; then
        VISION_OFFLOAD_NUM_LAYERS="${VISION_OFFLOAD_NUM_LAYERS:-20}"
    fi
}

# Resolve the M890 mock presets after BEST_LANG and the model dimensions.
sail_fixed_length_defaults() {
    [[ "$DATASET_PROVIDER" == mock ]] || return 0
    (( USE_PACKED_SEQUENCE == 0 && TP == 1 && PP == 1 && CP == 1 && SEQ_LEN == 8192 )) || return 0

    if [[ "$MODEL_VARIANT" == 122b_a10b && "$NUM_IMAGES" == 0 ]]; then
        ENABLE_DEEPEP_AUTOTUNE_DEFAULT="${ENABLE_DEEPEP_AUTOTUNE_DEFAULT:-1}"
    fi

    local blocks=32
    if (( NUM_IMAGES == 4 )); then
        [[ "$IMAGE_SIZE_W" == 1920 && ( "$IMAGE_SIZE_H" == 1080 || "$IMAGE_SIZE_H" == 1088 ) ]] || return 0
        if [[ "$MODEL_VARIANT" == 9b || "$MODEL_VARIANT" == 27b ]] &&
           (( RECOMPUTE_VISION == 0 && VISION_NUM_LAYERS >= 20 )); then
            VISION_OFFLOAD_NUM_LAYERS="${VISION_OFFLOAD_NUM_LAYERS:-20}"
        fi
        blocks=56
    elif (( NUM_IMAGES != 0 )); then
        return 0
    fi

    # The original benchmark used raw recompute flags in EXTRA_ARGS.
    if [[ "$MODEL_VARIANT" == 27b && -z "$RECOMPUTE_WAS_SET" && -z "$RECOMPUTE_MODE" &&
          "${EXTRA_ARGS:-}" != *--recompute-* ]] && (( USE_FSDP == 1 && NUM_LAYERS == 64 )); then
        RECOMPUTE_MODE=block
        RECOMPUTE_NUM_LAYERS="${RECOMPUTE_NUM_LAYERS:-$blocks}"
    fi
}

# Only tune the published mock text layouts, before parallel_validate computes GBS.
sail_text_defaults() {
    [[ "$DATASET_PROVIDER" == mock && -z "${BEST_LANG:-}" && "$LINEAR_CP_MODE" == chunkwise ]] || return 0
    (( NUM_IMAGES == 0 && USE_PACKED_SEQUENCE == 0 && MTP_NUM_LAYERS == 0 &&
       NPROC == 8 && PP == 1 && ETP == 1 )) || return 0
    (( MBS == 1 && GA == 8 )) || return 0
    case "$MODEL_VARIANT/$NNODES/$TP/$USE_FSDP" in
        2b/1/1/0|4b/1/1/0|9b/1/1/0|27b/2/2/1) ;;
        35b_a3b/2/1/0)
            [[ -z "${EP_WAS_SET:-}" && "$DISPATCHER" == flex &&
               "$MOE_DISPATCHER_BACKEND" == deepep ]] || return 0 ;;
        *) return 0 ;;
    esac
    case "$SEQ_LEN/$CP" in
        8192/1)
            [[ -z "${BATCH_WAS_SET:-}" ]] || return 0
            case "$MODEL_VARIANT" in
                2b) MBS=4; GA=2 ;;
                4b) MBS=2; GA=4; return 0 ;;
                35b_a3b)
                    [[ "$ENABLE_EP_OVERLAP" == 1 ]] || return 0
                    EP=8 ;;
                *) return 0 ;;
            esac
            ENABLE_GDN_GATED_OUTPUT_NORM_FUSION="${ENABLE_GDN_GATED_OUTPUT_NORM_FUSION:-1}" ;;
        16384/2|32768/4)
            [[ -z "$CUDA_GRAPH_MODULES" ]] || return 0
            case "$MODEL_VARIANT/$CP" in
                27b/2) return 0 ;;
                27b/4) CP_COMM_TYPE="${CP_COMM_TYPE:-all_gather}"; return 0 ;;
                4b/2|9b/4) CP_COMM_TYPE="${CP_COMM_TYPE:-a2a}" ;;
                35b_a3b/*) EP=8 ;;
            esac
            if [[ "${EXTRA_ARGS:-}" != *--cross-entropy-* ]]; then
                SAIL_CP_FLA=1
            fi ;;
    esac
}

sail_optimization_defaults() {
    SAIL_CP_FLA=0
    sail_text_defaults
    sail_fixed_length_defaults
    if (( NUM_EXPERTS == 0 )); then
        export MEGATRON_SWIGLU_USE_CUDAC="${MEGATRON_SWIGLU_USE_CUDAC:-1}"
        export MEGATRON_VISION_FUSION="${MEGATRON_VISION_FUSION:-1}"
        export MEGATRON_VISION_FIXED_LENGTH_ATTENTION="${MEGATRON_VISION_FIXED_LENGTH_ATTENTION:-1}"
        export MEGATRON_SKIP_SINGLETON_PIXEL_CAT="${MEGATRON_SKIP_SINGLETON_PIXEL_CAT:-1}"
        export MEGATRON_VISION_ROPE_TILED="${MEGATRON_VISION_ROPE_TILED:-1}"
        CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-fla}"
    fi
    upstream_optimization_defaults
}

sail_optimization_env() {
    upstream_optimization_env
    ENABLE_COPY_ENGINE="${ENABLE_COPY_ENGINE:-0}"
    case "$ENABLE_COPY_ENGINE" in
        1)
            export ENABLE_COPY_ENGINE=1
            export PCCL_CTA_POLICY=2
            export PCCL_CE_ENABLE_RS=1
            if [[ "$COPY_ENGINE_WRAPPER" == "1" ]]; then
                export PCCL_CE_ENABLE_AR=1
                export CPATH="/usr/local/pccl/nccl_wrapper/include${CPATH:+:$CPATH}"
                export CPLUS_INCLUDE_PATH="/usr/local/pccl/nccl_wrapper/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
                export LIBRARY_PATH="/usr/local/pccl/nccl_wrapper/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
                export LD_LIBRARY_PATH="/usr/local/pccl/nccl_wrapper/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            else
                export NCCL_CTA_POLICY=2
            fi
            ;;
        0)
            export ENABLE_COPY_ENGINE=0
            export PCCL_CTA_POLICY=0x1
            export PCCL_CE_ENABLE_RS=0
            if [[ "$COPY_ENGINE_WRAPPER" == "1" ]]; then
                export PCCL_CE_ENABLE_AR=0
            else
                export NCCL_CTA_POLICY=0x1
            fi
            ;;
        *)
            echo "ENABLE_COPY_ENGINE must be 0 or 1" >&2
            exit 2
            ;;
    esac

    export PCCL_GRAPH_REGISTER=0
    export PCCL_RAS_ENABLE="${PCCL_RAS_ENABLE:-0}"
    export TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL="${TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL:-0}"
    export NVTE_CPU_OFFLOAD_V1=1
    export UB_SKIPMC=1
    export NVTE_USE_CUTLASS_GROUPED_GEMM=1
    export NVTE_GG_ALLOW_FP32_ACCUM="${NVTE_GG_ALLOW_FP32_ACCUM:-1}"
    export NVTE_CUTLASS3_INCLUDE_DIR="${NVTE_CUTLASS3_INCLUDE_DIR:-/usr/local/lib/python3.12/site-packages/include/cutlass3}"
    export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1
}

sail_optimization_args() {
    QWEN35_IMPLEMENTATION="${QWEN35_IMPLEMENTATION:-sail}"
    case "$QWEN35_IMPLEMENTATION" in
        native|sail) ;;
        *) echo "QWEN35_IMPLEMENTATION must be native or sail" >&2; return 2 ;;
    esac
    local ce_impl="$CROSS_ENTROPY_FUSION_IMPL"
    local CROSS_ENTROPY_FUSION_IMPL="$ce_impl"
    [[ "$ce_impl" == fla ]] && CROSS_ENTROPY_FUSION_IMPL=none
    upstream_optimization_args || return $?
    if (( CP == 1 || SAIL_CP_FLA )) && [[ "$ce_impl" == fla ]]; then
        OPTIMIZATION_ARGS+=( --cross-entropy-loss-fusion --cross-entropy-fusion-impl fla )
    fi
    if [[ "$MODEL_VARIANT" == 2b && "${ENABLE_GDN_GATED_OUTPUT_NORM_FUSION:-0}" == 1 &&
          "${EXTRA_ARGS:-}" != *--gdn-gated-output-norm-fusion* ]]; then
        OPTIMIZATION_ARGS+=( --gdn-gated-output-norm-fusion )
    fi
    OPTIMIZATION_ARGS+=( --qwen35-implementation "$QWEN35_IMPLEMENTATION" )
    if [[ "$MODEL_VARIANT" == 27b ]]; then
        # Limit FSDP collectives that compete with backward GEMMs on PPU.
        if (( USE_FSDP == 1 && TP == 2 && USE_PACKED_SEQUENCE == 0 && ENABLE_COPY_ENGINE == 0 )) &&
           [[ "$DATASET_PROVIDER" == mock && -d /usr/local/PPU_SDK ]] &&
           (( CP == 2 || CP == 4 || CP == 8 || (CP == 1 && SEQ_LEN == 8192 && NUM_IMAGES == 0) )); then
            NCCL_COMMUNICATOR_CONFIG_PATH="${NCCL_COMMUNICATOR_CONFIG_PATH-$_HERE/qwen35-27b-fsdp-ppu.yaml}"
        fi

        export PYTORCH_ENABLE_BROADCAST_SPECIALIZATION=1

    fi
    if [[ "$MODEL_VARIANT" == 35b_a3b ]]; then
        if [[ "$DATASET_PROVIDER" == mock ]] && (( NUM_IMAGES == 0 && USE_PACKED_SEQUENCE == 0 )); then
            export MEGATRON_SWIGLU_USE_CUDAC="${MEGATRON_SWIGLU_USE_CUDAC:-1}"
        fi

        local deepep_autotune_arg=""
        if [[ "${ENABLE_DEEPEP_AUTOTUNE:-1}" == 1 && "$DISPATCHER" == flex &&
              "$MOE_DISPATCHER_BACKEND" == deepep ]]; then
            deepep_autotune_arg=--enable-deepep-autotune
        fi

        # Use the measured vision defaults for fixed-size image batches.
        if [[ "$DATASET_PROVIDER" == mock ]] &&
           (( NUM_IMAGES > 0 && USE_PACKED_SEQUENCE == 0 && DISABLE_VISION_ENCODER_OVERRIDE == 0 )); then
            export MEGATRON_VISION_FUSION="${MEGATRON_VISION_FUSION:-1}"
            export MEGATRON_VISION_ROPE_TILED="${MEGATRON_VISION_ROPE_TILED:-1}"
            export MEGATRON_SKIP_SINGLETON_PIXEL_CAT="${MEGATRON_SKIP_SINGLETON_PIXEL_CAT:-1}"
            if [[ -z "${VISION_OFFLOAD_NUM_LAYERS:-}" ]] && (( VISION_NUM_LAYERS > 1 && RECOMPUTE_VISION == 0 )); then
                VISION_OFFLOAD_NUM_LAYERS=$(( VISION_NUM_LAYERS > 20 ? 20 : VISION_NUM_LAYERS - 1 ))
            fi
        fi

        # DeepEP-specific settings, only relevant for the 35B-A3B MoE.
        export DEEPEP_NUM_MAX_ICN_PEERS="${DEEPEP_NUM_MAX_ICN_PEERS:-$EP}"
        export DEEP_EP_WARMUP_ENABLED=1
        export MEGATRON_VISION_FIXED_LENGTH_ATTENTION="${MEGATRON_VISION_FIXED_LENGTH_ATTENTION:-1}"
        export PYTORCH_ENABLE_BROADCAST_SPECIALIZATION=1

        OPTIMIZATION_ARGS+=(
            ${deepep_autotune_arg:+"$deepep_autotune_arg"}
        )
    elif [[ "$MODEL_VARIANT" == 122b_a10b ]]; then
        local -a deepep_autotune_args=()
        if (( CP == 1 )) && [[ "${ENABLE_DEEPEP_AUTOTUNE:-${ENABLE_DEEPEP_AUTOTUNE_DEFAULT:-0}}" == 1 &&
                               "$DISPATCHER" == flex && "$MOE_DISPATCHER_BACKEND" == deepep ]]; then
            deepep_autotune_args=( --enable-deepep-autotune )
        fi

        # DeepEP-specific settings.
        export DEEPEP_NUM_MAX_ICN_PEERS
        export DEEP_EP_WARMUP_ENABLED=1
        export PYTORCH_ENABLE_BROADCAST_SPECIALIZATION=1
        export TORCHDYNAMO_DISABLE=1
        export TORCHINDUCTOR_COMPILE_THREADS=1

        OPTIMIZATION_ARGS+=(
            ${deepep_autotune_args[@]+"${deepep_autotune_args[@]}"}
        )
    fi
    (( ENABLE_VISION_CP == 1 )) && OPTIMIZATION_ARGS+=( --enable-vision-cp )
    if (( DISABLE_VISION_ENCODER_OVERRIDE == 0 )) &&
       { (( NUM_IMAGES > 0 )) || [[ "$DATASET_PROVIDER" != mock ]]; } &&
       [[ "${ENABLE_VISION_OFFLOAD:-1}" == 1 && "${VISION_OFFLOAD_NUM_LAYERS:-0}" != 0 ]]; then
        OPTIMIZATION_ARGS+=( --vision-offload-num-layers "$VISION_OFFLOAD_NUM_LAYERS" )
    fi
    return 0
}

# Recipe-only model/data arguments live with the SAIL entry selection.
sail_model_args() {
    QWEN_MODEL_ARGS+=( --num-images "$NUM_IMAGES" )
    [[ -n "$IMAGE_SIZE_W" ]] && QWEN_MODEL_ARGS+=( --image-size-w "$IMAGE_SIZE_W" )
    [[ -n "$MODEL_IMAGE_SIZE_H" ]] && QWEN_MODEL_ARGS+=( --image-size-h "$MODEL_IMAGE_SIZE_H" )
    if (( DISABLE_VISION_ENCODER_OVERRIDE == 1 )) || { (( NUM_IMAGES == 0 )) && [[ "$DATASET_PROVIDER" == mock ]]; }; then
        QWEN_MODEL_ARGS+=( --disable-vision-encoder )
    fi
    return 0
}
