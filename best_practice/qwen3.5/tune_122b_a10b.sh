#!/usr/bin/env bash
#
# MFU tuning for Qwen3.5-VL 122B-A10B (MoE, FSDP) — Megatron-LM-for-sail path
#
# Usage:
#   bash tune_122b_a10b.sh
#
# Eight nodes, TP=1, PP=1, EP=16, DP=64, MBS 1 x GA 2, so global batch 128 and
# DEEPEP_NUM_MAX_ICN_PEERS follows EP at CP=1. Megatron-FSDP shards parameters,
# gradients and optimizer state across the DP ranks.
#
# CP handling:
#   * --linear-cp-mode is chunkwise at CP=1 and headwise at CP>1: chunkwise
#     deadlocks at the first GDN layer on this model at CP>1.
#   * At CP>1 the all-to-all dispatcher replaces the DeepEP flex dispatcher and
#     forced routing is dropped.
#   * The vision tower runs on the language ranks, so --enable-vision-cp
#     shards the images across CP ranks (inert at CP=1).
#
# Set ENABLE_DEEPEP_AUTOTUNE=1 to tune the legacy DeepEP chunks at CP=1.
# Recompute follows SEQ_LEN (full at 8192 and above, off below); an explicit
# RECOMPUTE always wins.
#
# Launch the same command on all eight nodes; only RANK differs.
# Results are saved under $OUTPUT_DIR/<tag>/train_node<RANK>.log

OUTPUT_DIR_DEFAULT="./mfu_tuning_122b_megatron"
NNODES_DEFAULT=8
MASTER_PORT_DEFAULT=29624
HF_MODEL_DEFAULT="Qwen/Qwen3.5-122B-A10B"

MODEL_VARIANT="${MODEL_VARIANT:-122b_a10b}"
TP="${TP:-1}"
EP="${EP:-16}"
PP="${PP:-1}"
CP="${CP:-1}"
MBS="${MBS:-1}"
GA="${GA:-2}"
NUM_IMAGES="${NUM_IMAGES:-1}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
if [[ "${IMAGE_SIZE_W:-}" == 1920 && "${IMAGE_SIZE_H:-}" == 1080 ]]; then
    IMAGE_SEQ_LENGTH="${IMAGE_SEQ_LENGTH:-8192}"
else
    IMAGE_SEQ_LENGTH="${IMAGE_SEQ_LENGTH:-1024}"
fi
if [[ "${ENABLE_VISION_OFFLOAD:-0}" == 1 ]]; then
    VISION_OFFLOAD_NUM_LAYERS="${VISION_OFFLOAD_NUM_LAYERS:-20}"
fi
SEQ_LEN="${SEQ_LEN:-8192}"
ENABLE_VISION_CP="${ENABLE_VISION_CP:-1}"
if [[ "${ENABLE_TE_GRAPH:-0}" == 1 ]]; then
    CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-${CUDA_GRAPH_SCOPE:-attn,moe_router,moe_preprocess}}"
    CUDA_GRAPH_WARMUP_STEPS="${CUDA_GRAPH_WARMUP_STEPS:-${CUDA_GRAPH_WARMUP:-3}}"
fi
CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-}"
USE_FSDP_DEFAULT=1
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-1}"

# GDN CP strategy. Chunkwise deadlocks on this model at CP>1 (py-spy: ranks
# split between build_cp_context and the MoE allgather), so CP>1 uses headwise.
if [[ "$CP" == "1" ]]; then
    LINEAR_CP_MODE="${LINEAR_CP_MODE:-chunkwise}"
else
    LINEAR_CP_MODE="${LINEAR_CP_MODE:-headwise}"
fi

# CP>1 cannot use the DeepEP flex dispatcher yet (its static NVL buffer overflows
# at 122B cp2/16k); the allgather dispatcher only needs allgather/reduce-scatter
# on the expert group. Those cells only have to complete, not win on throughput.
deepep_autotune_args=()
if [[ "$CP" == "1" ]]; then
    DISPATCHER="${DISPATCHER:-${MOE_DISPATCHER_TYPE:-flex}}"
    MOE_DISPATCHER_BACKEND="${MOE_DISPATCHER_BACKEND:-deepep}"
    FORCE_LOAD_BALANCING="${FORCE_LOAD_BALANCING:-1}"
    if [[ "${ENABLE_DEEPEP_AUTOTUNE:-0}" == 1 && "$DISPATCHER" == flex &&
          "$MOE_DISPATCHER_BACKEND" == deepep ]]; then
        deepep_autotune_args+=( --enable-deepep-autotune )
    fi
else
    DISPATCHER="${DISPATCHER:-${MOE_DISPATCHER_TYPE:-alltoall}}"
    FORCE_LOAD_BALANCING="${FORCE_LOAD_BALANCING:-0}"
fi

# DeepEP only takes the fabric path when this equals the EP group size and the
# group spans more ranks than one node. CP>1 stays on the RDMA path: the fabric
# peer mapping does not cover the CP rank layout yet.
if [[ "$CP" == "1" ]]; then
    DEEPEP_NUM_MAX_ICN_PEERS="${DEEPEP_NUM_MAX_ICN_PEERS:-$EP}"
else
    DEEPEP_NUM_MAX_ICN_PEERS="${DEEPEP_NUM_MAX_ICN_PEERS:-1}"
fi

# Recompute follows SEQ_LEN (full at 8192 and above, off below); an explicit
# RECOMPUTE always wins.
if [[ -z "${RECOMPUTE:-}" ]]; then
    if (( SEQ_LEN >= 8192 )); then
        RECOMPUTE=1
    else
        RECOMPUTE=0
    fi
fi

source "$(dirname "${BASH_SOURCE[0]}")/internal/common.sh"
apply_megatron_env

legacy_graph_args=()
if [[ "${ENABLE_TE_GRAPH:-0}" == 1 && -n "$CUDA_GRAPH_MODULES" ]]; then
    if [[ "$RECOMPUTE_MODE" == full || ( -z "$RECOMPUTE_MODE" && "$RECOMPUTE" == 1 ) ]]; then
        echo "Full recompute conflicts with ENABLE_TE_GRAPH=1" >&2
        exit 2
    fi
    legacy_graph_args=( --use-te-rng-tracker )
fi
offload_args=()
if [[ "${ENABLE_FINE_OFFLOAD:-0}" == 1 ]]; then
    if [[ -z "$CUDA_GRAPH_MODULES" ]]; then
        echo "ENABLE_FINE_OFFLOAD=1 requires TE CUDA graphs" >&2
        exit 2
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

run_megatron "122ba10b_${SEQ_LEN}seq_${NUM_IMAGES}img_${IMAGE_SIZE_W:-$IMAGE_SIZE}x${IMAGE_SIZE_H:-$IMAGE_SIZE}_${MBS}mbs_${GA}ga_${NNODES}n_fsdp_dp${DP}${TAG_SUFFIX:-}" \
    ${deepep_autotune_args[@]+"${deepep_autotune_args[@]}"} \
    ${legacy_graph_args[@]+"${legacy_graph_args[@]}"} \
    ${offload_args[@]+"${offload_args[@]}"} ${EXTRA_ARGS:-}
