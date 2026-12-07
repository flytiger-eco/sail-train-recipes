#!/usr/bin/env bash
# Optimizations supported by upstream MCore. Apply first; SAIL can extend them.
# The apply selects model defaults and the deferred environment/argument hooks;
# those hooks run after common.sh has resolved topology and data geometry.

apply_upstream_optimizations() {
    OPTIMIZATION_DEFAULTS=upstream_optimization_defaults
    OPTIMIZATION_ENV=upstream_optimization_env
    OPTIMIZATION_ARGS_BUILDER=upstream_optimization_args
    QWEN35_RUNTIME=upstream
    ENTRYPOINT="${ENTRYPOINT_OVERRIDE:-$MEGATRON_LM_PATH/examples/multimodal_dev/pretrain_multimodal.py}"
    MODEL_RUNTIME_DEFAULTS=upstream_model_defaults
    # Recipe tuning defaults for upstream CUDA Graph options.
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
            # All 35B cells run eager: CUDA Graph capture crashes above 20 SMs,
            # and the 32-SM eager path beats every graph combination measured
            # (text 9.39 vs 9.85, 4k-text 4.94 vs 5.09, 4k-2img 11.45 vs 12.33,
            # cp2 11.42 vs 11.79). An explicit override still wins.
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-}"
            ;;
        122b_a10b)
            if [[ "${ENABLE_TE_GRAPH:-0}" == 1 ]]; then
                CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-${CUDA_GRAPH_SCOPE:-attn,moe_router,moe_preprocess}}"
                CUDA_GRAPH_WARMUP_STEPS="${CUDA_GRAPH_WARMUP_STEPS:-${CUDA_GRAPH_WARMUP:-3}}"
            fi
            CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-}"
            ;;
    esac
}

upstream_optimization_defaults() {
    if [[ "$MODEL_VARIANT" == 35b_a3b ]]; then
        CP_COMM_TYPE="${CP_COMM_TYPE:-p2p}"
        ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-1}"
        ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-1}"
        # Every 35B cell runs eager (see the graph-module policy), so all of them
        # get 32 DeepEP SMs; 20 SMs measured 3-7% slower per cell.
        MOE_DEEPEP_NUM_SMS="${MOE_DEEPEP_NUM_SMS:-32}"
    fi
    # 122B-A10B has a single KV head, so a2a cannot split K/V across CP ranks.
    if [[ "$MODEL_VARIANT" == 122b_a10b ]] && (( CP > 1 )); then
        CP_COMM_TYPE="${CP_COMM_TYPE:-p2p}"
    fi
    if (( NUM_EXPERTS == 0 )); then
        CP_COMM_TYPE="${CP_COMM_TYPE:-p2p}"
        ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-1}"
        ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-1}"
    else
        CP_COMM_TYPE="${CP_COMM_TYPE:-a2a}"
        ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-0}"
        ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-0}"
    fi
    CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-none}"
}

upstream_optimization_env() {
    # _ProcessGroupWrapper (installed by TORCH_DISTRIBUTED_DEBUG=DETAIL) does
    # not implement the coalesced collectives Megatron-FSDP requires; it fails
    # the first parameter unshard with "Backend nccl does not support
    # allgather_into_tensor_coalesced".
    if [[ "${TORCH_DISTRIBUTED_DEBUG:-}" == "DETAIL" ]] &&
       [[ "${USE_FSDP:-0}" == 1 || "${ENABLE_FINE_OFFLOAD:-0}" == 1 ]]; then
        echo "warning: TORCH_DISTRIBUTED_DEBUG=DETAIL breaks Megatron-FSDP coalesced" >&2
        echo "all-gathers via _ProcessGroupWrapper; disabling it for this run." >&2
        unset TORCH_DISTRIBUTED_DEBUG
    fi
    export PYTHONPATH="${MEGATRON_LM_PATH}${PYTHONPATH:+:$PYTHONPATH}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export FLA_CACHE_MODE="${FLA_CACHE_MODE:-default}"
    export NCCL_GRAPH_REGISTER=0
    export MEGATRON_LOGGING_LEVEL=20
    export TRITON_CACHE_DIR=/tmp/triton_cache_$(hostname)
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

apply_megatron_env() {
    "$OPTIMIZATION_ENV"
}

upstream_optimization_args() {
    OPTIMIZATION_ARGS=()
    if (( ENABLE_GDN_FUSED_PRE_GDR == 1 )); then
        OPTIMIZATION_ARGS+=( --gdn-pre-gated-delta-rule-fusion )
    fi
    # Upstream supports native and TE CE; the FLA implementation belongs to SAIL.
    local ce_impl="$CROSS_ENTROPY_FUSION_IMPL"
    case "$ce_impl" in
        none|native|te) ;;
        *) echo "Upstream CE supports none, native or te; enable SAIL for $ce_impl" >&2; return 2 ;;
    esac
    if (( CP == 1 )) && [[ "$ce_impl" != "none" ]]; then
        OPTIMIZATION_ARGS+=( --cross-entropy-loss-fusion --cross-entropy-fusion-impl "$ce_impl" )
    fi
    if [[ -n "$CUDA_GRAPH_MODULES" ]]; then
        # Megatron asserts this pairing: TE CUDA graphs plus expandable
        # segments illegal-access unless the graph is kept out of the NCCL
        # registration path.
        export NCCL_GRAPH_REGISTER=0
        local -a graph_modules
        IFS=',' read -r -a graph_modules <<< "$CUDA_GRAPH_MODULES"
        OPTIMIZATION_ARGS+=(
            --cuda-graph-impl transformer_engine
            --cuda-graph-modules "${graph_modules[@]}"
            --cuda-graph-warmup-steps "$CUDA_GRAPH_WARMUP_STEPS"
        )
    fi

    if [[ "$MODEL_VARIANT" == 35b_a3b ]]; then
        local ep_overlap_arg=""
        local delay_wgrad_arg=""
        if [[ "${ENABLE_EP_OVERLAP:-0}" == 1 ]]; then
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
        # Fine-grained activation offload is supported eager (no CUDA Graph
        # requirement) on the 35B hybrid MoE, including with Megatron-FSDP.
        local -a fine_offload_args=()
        if [[ "${ENABLE_FINE_OFFLOAD:-0}" == 1 ]]; then
            local offload_modules_csv="${OFFLOAD_MODULES:-expert_fc1,moe_act,gdp_qkv,attn_norm,mlp_norm}"
            local -a offload_modules
            IFS=',' read -r -a offload_modules <<< "$offload_modules_csv"
            fine_offload_args=(
                --fine-grained-activation-offloading
                --offload-modules "${offload_modules[@]}"
            )
        fi
        OPTIMIZATION_ARGS+=(
            ${ep_overlap_arg:+"$ep_overlap_arg"} ${delay_wgrad_arg:+"$delay_wgrad_arg"}
            ${gdn_output_norm_arg:+"$gdn_output_norm_arg"}
            ${fine_offload_args[@]+"${fine_offload_args[@]}"}
        )
    elif [[ "$MODEL_VARIANT" == 122b_a10b ]]; then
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

        OPTIMIZATION_ARGS+=(
            ${legacy_graph_args[@]+"${legacy_graph_args[@]}"}
            ${offload_args[@]+"${offload_args[@]}"}
        )
    fi
    return 0
}

# Use NVIDIA's original entry and data provider, without importing qwen35_recipe.
# The built-in mock dataset is one square image; rectangular/multi-image/text-only
# mock batches, vision CP, and the Qwen3.5 EP schedule are recipe extensions.
upstream_model_defaults() {
    if [[ "$DATASET_PROVIDER" == mock ]]; then
        echo "UPSTREAM: using native single-image mock data (${IMAGE_SIZE}x${IMAGE_SIZE}); recipe NUM_IMAGES/IMAGE_SIZE_W/H do not apply." >&2
        NUM_IMAGES=1
        IMAGE_SIZE_W=""
        IMAGE_SIZE_H=""
    fi
    ENABLE_VISION_CP=0
    DISABLE_VISION_ENCODER_OVERRIDE=0
    if [[ "${ENABLE_EP_OVERLAP:-0}" == 1 ]]; then
        echo "Qwen3.5 EP overlap requires the SAIL recipe schedule; disable ENABLE_EP_OVERLAP for upstream." >&2
        return 2
    fi
}
