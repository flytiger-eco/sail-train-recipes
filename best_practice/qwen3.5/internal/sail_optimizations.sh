#!/usr/bin/env bash
# SAIL-specific optimizations for Qwen3.5. Sourced by common.sh.
# Keep custom CLI additions and their runtime environment in this file.
# Existing environment overrides remain supported; MCore is selected explicitly.

sail_model_optimization_defaults() {
    case "$MODEL_VARIANT" in
        2b)
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn}"
            ;;
        4b)
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn}"
            ;;
        9b)
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn}"
            ;;
        27b)
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-}"
            ;;
        35b_a3b)
            ENABLE_EP_OVERLAP="${ENABLE_EP_OVERLAP:-0}"
            if [[ "$ENABLE_EP_OVERLAP" == 1 ]]; then
                CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn,moe_router,moe_preprocess}"
            else
                CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn}"
            fi
            COPY_ENGINE_WRAPPER=1
            CP_COMM_TYPE="${CP_COMM_TYPE:-p2p}"
            ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-1}"
            ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-1}"
            CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-fla}"
            MOE_DEEPEP_NUM_SMS="${MOE_DEEPEP_NUM_SMS:-20}"
            ;;
        122b_a10b)
            if [[ "${ENABLE_VISION_OFFLOAD:-0}" == 1 ]]; then
                VISION_OFFLOAD_NUM_LAYERS="${VISION_OFFLOAD_NUM_LAYERS:-20}"
            fi
            if [[ "${ENABLE_TE_GRAPH:-0}" == 1 ]]; then
                CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-${CUDA_GRAPH_SCOPE:-attn,moe_router,moe_preprocess}}"
                CUDA_GRAPH_WARMUP_STEPS="${CUDA_GRAPH_WARMUP_STEPS:-${CUDA_GRAPH_WARMUP:-3}}"
            fi
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-}"
            ;;
    esac
}

apply_megatron_env() {
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
    export FLA_CACHE_MODE="${FLA_CACHE_MODE:-default}"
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

    export NCCL_GRAPH_REGISTER=0
    export PCCL_GRAPH_REGISTER=0
    export PCCL_RAS_ENABLE="${PCCL_RAS_ENABLE:-0}"
    export TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL="${TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL:-0}"
    export MEGATRON_LOGGING_LEVEL=20
    export NVTE_CPU_OFFLOAD_V1=1
    export UB_SKIPMC=1
    export NVTE_USE_CUTLASS_GROUPED_GEMM=1
    export NVTE_GG_ALLOW_FP32_ACCUM="${NVTE_GG_ALLOW_FP32_ACCUM:-1}"
    export NVTE_CUTLASS3_INCLUDE_DIR="${NVTE_CUTLASS3_INCLUDE_DIR:-/usr/local/lib/python3.12/site-packages/include/cutlass3}"
    export TRITON_CACHE_DIR=/tmp/triton_cache_$(hostname)
    export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1
    # The fused-attention kernels run through TE on this path.
    export NVTE_FUSED_ATTN=1
    # Match Megatron's TP/CP launch validation for non-FSDP recipes.
    local default_connections=1
    if (( USE_FSDP == 1 )); then
        default_connections=8
    fi
    # The dev launch combining Graph and EP overlap leaves the queue count unset.
    if [[ "$MODEL_VARIANT" != 35b_a3b || "${ENABLE_EP_OVERLAP:-0}" != 1 || -z "$CUDA_GRAPH_MODULES" ]]; then
        export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-$default_connections}"
    fi
}

sail_dense_optimization_defaults() {
    export MEGATRON_SWIGLU_USE_CUDAC="${MEGATRON_SWIGLU_USE_CUDAC:-1}"
    export MEGATRON_VISION_FUSION="${MEGATRON_VISION_FUSION:-1}"
    export MEGATRON_VISION_FIXED_LENGTH_ATTENTION="${MEGATRON_VISION_FIXED_LENGTH_ATTENTION:-1}"
    export MEGATRON_SKIP_SINGLETON_PIXEL_CAT="${MEGATRON_SKIP_SINGLETON_PIXEL_CAT:-1}"
    export MEGATRON_VISION_ROPE_TILED="${MEGATRON_VISION_ROPE_TILED:-1}"
    CP_COMM_TYPE="${CP_COMM_TYPE:-p2p}"
    ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-1}"
    ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-1}"
    CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-fla}"
}

sail_moe_optimization_defaults() {
    CP_COMM_TYPE="${CP_COMM_TYPE:-a2a}"
    ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-0}"
    ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-0}"
    CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-none}"
}

sail_optimization_args() {
    QWEN35_IMPLEMENTATION="${QWEN35_IMPLEMENTATION:-sail}"
    case "$QWEN35_IMPLEMENTATION" in
        native|sail) ;;
        *) echo "QWEN35_IMPLEMENTATION must be native or sail" >&2; return 2 ;;
    esac
    SAIL_OPTIMIZATION_ARGS=( --qwen35-implementation "$QWEN35_IMPLEMENTATION" )
    if (( ENABLE_GDN_FUSED_PRE_GDR == 1 )); then
        SAIL_OPTIMIZATION_ARGS+=( --gdn-pre-gated-delta-rule-fusion )
    fi
    # The pinned Megatron rejects TE CE on TE < 2.19. These recipes use the
    # tested FLA adapter; native remains available without bypassing that guard.
    local ce_impl="$CROSS_ENTROPY_FUSION_IMPL"
    if (( CP == 1 )) && [[ "$ce_impl" != "none" ]]; then
        SAIL_OPTIMIZATION_ARGS+=( --cross-entropy-loss-fusion --cross-entropy-fusion-impl "$ce_impl" )
    fi
    if [[ -n "$CUDA_GRAPH_MODULES" ]]; then
        # Megatron asserts this pairing: TE CUDA graphs plus expandable
        # segments illegal-access unless the graph is kept out of the NCCL
        # registration path.
        export NCCL_GRAPH_REGISTER=0
        local -a graph_modules
        IFS=',' read -r -a graph_modules <<< "$CUDA_GRAPH_MODULES"
        SAIL_OPTIMIZATION_ARGS+=(
            --cuda-graph-impl transformer_engine
            --cuda-graph-modules "${graph_modules[@]}"
            --cuda-graph-warmup-steps "$CUDA_GRAPH_WARMUP_STEPS"
        )
    fi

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


        local ep_overlap_arg=""
        local delay_wgrad_arg=""
        if [[ "$ENABLE_EP_OVERLAP" == 1 ]]; then
            if (( NUM_IMAGES != 0 || USE_PACKED_SEQUENCE != 0 || TP != 1 || CP != 1 || PP != 1 ||
                  EP < 2 || MTP_NUM_LAYERS != 0 || USE_FSDP != 0 || RECOMPUTE != 0 )) ||
               [[ ${RECOMPUTE_MODE:-none} != none ]]; then
                echo "EP overlap requires fixed-length text, TP=CP=PP=1, EP>1, and MTP/FSDP/recompute off" >&2
                return 2
            fi
            if [[ -n "$CUDA_GRAPH_MODULES" && ! "$CUDA_GRAPH_MODULES" =~ ^(attn|moe_router|moe_preprocess)(,(attn|moe_router|moe_preprocess))*$ ]]; then
                echo "EP overlap only supports CUDA Graph for attn, moe_router and moe_preprocess" >&2
                return 2
            fi
            ep_overlap_arg=--overlap-moe-expert-parallel-comm
            [[ "${DELAY_WGRAD:-0}" == 1 ]] && delay_wgrad_arg=--delay-wgrad-compute
        fi

        local gdn_output_norm_arg=""
        if [[ "${ENABLE_GDN_GATED_OUTPUT_NORM_FUSION:-0}" == 1 ]]; then
            gdn_output_norm_arg=--gdn-gated-output-norm-fusion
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

        SAIL_OPTIMIZATION_ARGS+=(
            ${ep_overlap_arg:+"$ep_overlap_arg"} ${delay_wgrad_arg:+"$delay_wgrad_arg"}
            ${gdn_output_norm_arg:+"$gdn_output_norm_arg"}
            ${deepep_autotune_arg:+"$deepep_autotune_arg"}
        )
    elif [[ "$MODEL_VARIANT" == 122b_a10b ]]; then
        local -a deepep_autotune_args=()
        if (( CP == 1 )) && [[ "${ENABLE_DEEPEP_AUTOTUNE:-${ENABLE_DEEPEP_AUTOTUNE_DEFAULT:-0}}" == 1 &&
                               "$DISPATCHER" == flex && "$MOE_DISPATCHER_BACKEND" == deepep ]]; then
            deepep_autotune_args=( --enable-deepep-autotune )
        fi

        local -a legacy_graph_args=()
        if [[ "${ENABLE_TE_GRAPH:-0}" == 1 && -n "$CUDA_GRAPH_MODULES" ]]; then
            if [[ "$RECOMPUTE_MODE" == full || ( -z "$RECOMPUTE_MODE" && "$RECOMPUTE" == 1 ) ]]; then
                echo "Full recompute conflicts with ENABLE_TE_GRAPH=1" >&2
                return 2
            fi
            legacy_graph_args=( --use-te-rng-tracker )
        fi
        local -a offload_args=()
        if [[ "${ENABLE_FINE_OFFLOAD:-0}" == 1 ]]; then
            if [[ -z "$CUDA_GRAPH_MODULES" ]]; then
                echo "ENABLE_FINE_OFFLOAD=1 requires TE CUDA graphs" >&2
                return 2
            fi
            IFS=, read -r -a offload_modules <<< "${OFFLOAD_MODULES:-core_attn,qkv_linear}"
            offload_args=( --fine-grained-activation-offloading --offload-modules "${offload_modules[@]}" )
        fi

        # DeepEP-specific settings.
        export DEEPEP_NUM_MAX_ICN_PEERS
        export DEEP_EP_WARMUP_ENABLED=1
        export PYTORCH_ENABLE_BROADCAST_SPECIALIZATION=1
        export TORCHDYNAMO_DISABLE=1
        export TORCHINDUCTOR_COMPILE_THREADS=1

        SAIL_OPTIMIZATION_ARGS+=(
            ${deepep_autotune_args[@]+"${deepep_autotune_args[@]}"}
            ${legacy_graph_args[@]+"${legacy_graph_args[@]}"}
            ${offload_args[@]+"${offload_args[@]}"}
        )
    fi
    (( ENABLE_VISION_CP == 1 )) && SAIL_OPTIMIZATION_ARGS+=( --enable-vision-cp )
    if (( DISABLE_VISION_ENCODER_OVERRIDE == 0 )) &&
       { (( NUM_IMAGES > 0 )) || [[ "$DATASET_PROVIDER" != mock ]]; } &&
       [[ "${ENABLE_VISION_OFFLOAD:-1}" == 1 && "${VISION_OFFLOAD_NUM_LAYERS:-0}" != 0 ]]; then
        SAIL_OPTIMIZATION_ARGS+=( --vision-offload-num-layers "$VISION_OFFLOAD_NUM_LAYERS" )
    fi
    return 0
}
