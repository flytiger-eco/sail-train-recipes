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
SEQ_LEN="${SEQ_LEN:-8192}"
ENABLE_VISION_CP="${ENABLE_VISION_CP:-1}"
USE_FSDP_DEFAULT=1
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-1}"

# Resolve these defaults after the common launcher has applied BEST_LANG.
apply_recipe_parallel_defaults() {
    if [[ "$CP" == "1" ]]; then
        LINEAR_CP_MODE="${LINEAR_CP_MODE:-chunkwise}"
        DISPATCHER="${DISPATCHER:-${MOE_DISPATCHER_TYPE:-flex}}"
        MOE_DISPATCHER_BACKEND="${MOE_DISPATCHER_BACKEND:-deepep}"
        FORCE_LOAD_BALANCING="${FORCE_LOAD_BALANCING:-1}"
        ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-${ENABLE_GRAD_OVERLAP_DEFAULT:-0}}"
        DEEPEP_NUM_MAX_ICN_PEERS="${DEEPEP_NUM_MAX_ICN_PEERS:-$EP}"
    else
        # Headwise avoids a GDN deadlock. All-to-all avoids the DeepEP buffer
        # limit and the fabric peer map that only covers CP=1.
        LINEAR_CP_MODE="${LINEAR_CP_MODE:-headwise}"
        DISPATCHER="${DISPATCHER:-${MOE_DISPATCHER_TYPE:-alltoall}}"
        DEEPEP_NUM_MAX_ICN_PEERS="${DEEPEP_NUM_MAX_ICN_PEERS:-1}"
    fi
}

# Long sequences at TP=1 trade recomputation for fine-grained activation
# offloading: qkv_linear/core_attn/attn_proj and the MoE expert activations
# dominate the footprint, and the offload hooks ride on TE CUDA graphs.
if [[ -z "${TP1_OFFLOAD:-}" ]]; then
    if [[ "$TP" == 1 ]] && (( SEQ_LEN > 4096 )); then
        TP1_OFFLOAD=1
    else
        TP1_OFFLOAD=0
    fi
fi
if [[ "$TP1_OFFLOAD" == 1 ]]; then
    ENABLE_TE_GRAPH="${ENABLE_TE_GRAPH:-1}"
    if [[ "$ENABLE_TE_GRAPH" == 1 ]]; then
        CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES:-attn}"
        ENABLE_FINE_OFFLOAD="${ENABLE_FINE_OFFLOAD:-1}"
        OFFLOAD_MODULES="${OFFLOAD_MODULES:-qkv_linear,core_attn,attn_proj,expert_fc1,moe_act}"
    fi
fi

# Recompute follows SEQ_LEN (full at 8192 and above, off below); an explicit
# RECOMPUTE always wins. TP=1 long sequences prefer offloading to recompute.
if [[ -z "${RECOMPUTE:-}" ]]; then
    if [[ "$TP1_OFFLOAD" == 1 ]]; then
        RECOMPUTE=0
    elif (( SEQ_LEN >= 8192 )); then
        RECOMPUTE=1
    else
        RECOMPUTE=0
    fi
fi

source "$(dirname "${BASH_SOURCE[0]}")/internal/common.sh"
apply_megatron_env

run_megatron "122ba10b_${SEQ_LEN}seq_${NUM_IMAGES}img_${IMAGE_SIZE_W:-$IMAGE_SIZE}x${IMAGE_SIZE_H:-$IMAGE_SIZE}_${MBS}mbs_${GA}ga_${NNODES}n_fsdp_dp${DP}${TAG_SUFFIX:-}" \
    ${EXTRA_ARGS:-}
