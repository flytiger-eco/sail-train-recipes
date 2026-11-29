#!/usr/bin/env bash
#
# MFU tuning for Qwen3.5-VL 35B-A3B (MoE) — Megatron-LM-for-sail path
#
# Usage:
#   bash tune_35b_a3b.sh
#
# Two nodes, TP=1, EP=16, DP=16, MBS 1 x GA 8 (global batch 128), with the flex
# DeepEP dispatcher and forced load balancing for the perf rows. The vision
# tower runs on the language ranks and --enable-vision-cp shards the images
# across CP ranks (inert at CP=1).
#
# Use the processed 1920x1088 image geometry from the dev mock dataset.
# For the 4096-token text-only row set NUM_IMAGES=0 and SEQ_LEN=4096.
# Set ENABLE_EP_OVERLAP=1 for fixed-length text with TP=CP=PP=1 and EP>1.
# Set ENABLE_GDN_GATED_OUTPUT_NORM_FUSION=1 to fuse GDN output RMSNorm and gating.
# Set ENABLE_DEEPEP_AUTOTUNE=0 to disable DeepEP dispatch and combine tuning.
#
# Launch the same command on both nodes; only RANK differs.
# Results are saved under $OUTPUT_DIR/<tag>/train_node<RANK>.log

OUTPUT_DIR_DEFAULT="./mfu_tuning_35b_a3b_mimo_cp"
NNODES_DEFAULT=2
MASTER_PORT_DEFAULT=29500
HF_MODEL_DEFAULT="Qwen/Qwen3.5-35B-A3B"
COPY_ENGINE_WRAPPER=1

MODEL_VARIANT="${MODEL_VARIANT:-35b_a3b}"
TP="${TP:-1}"
EP="${EP:-16}"
PP="${PP:-1}"
CP="${CP:-1}"
MBS="${MBS:-1}"
GA="${GA:-8}"
NUM_IMAGES="${NUM_IMAGES:-2}"
IMAGE_SIZE_W="${IMAGE_SIZE_W:-1920}"
IMAGE_SIZE_H="${IMAGE_SIZE_H:-1080}"
IMAGE_SEQ_LENGTH="${IMAGE_SEQ_LENGTH:-8192}"
SEQ_LEN="${SEQ_LEN:-4096}"
ENABLE_VISION_CP="${ENABLE_VISION_CP:-1}"
ENABLE_EP_OVERLAP="${ENABLE_EP_OVERLAP:-0}"
if [[ "$ENABLE_EP_OVERLAP" == 1 ]]; then
    CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn,moe_router,moe_preprocess}"
else
    CUDA_GRAPH_MODULES="${CUDA_GRAPH_MODULES-attn}"
fi
USE_FSDP_DEFAULT=0
# The Bridge benchmark disables MTP before it constructs the model.
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-0}"
CP_COMM_TYPE="${CP_COMM_TYPE:-p2p}"
ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-1}"
ENABLE_GDN_FUSED_PRE_GDR="${ENABLE_GDN_FUSED_PRE_GDR:-1}"
CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-fla}"
LR="${LR:-5e-6}"
MIN_LR="${MIN_LR:-5e-7}"
LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-200}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-300000}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.033}"
MANUAL_GC_INTERVAL="${MANUAL_GC_INTERVAL:-100}"
EVAL_INTERVAL="${EVAL_INTERVAL:-0}"
EVAL_ITERS="${EVAL_ITERS:-0}"
LOG_PARAMS_NORM="${LOG_PARAMS_NORM:-0}"
DISPATCHER="${DISPATCHER:-flex}"
MOE_DISPATCHER_BACKEND="${MOE_DISPATCHER_BACKEND:-deepep}"
MOE_DEEPEP_NUM_SMS="${MOE_DEEPEP_NUM_SMS:-20}"
MOE_ROUTER_LOAD_BALANCING_TYPE="${MOE_ROUTER_LOAD_BALANCING_TYPE:-global_aux_loss}"
FORCE_LOAD_BALANCING="${FORCE_LOAD_BALANCING:-1}"

source "$(dirname "${BASH_SOURCE[0]}")/internal/common.sh"
apply_megatron_env

if [[ "$DATASET_PROVIDER" == mock ]] && (( NUM_IMAGES == 0 && USE_PACKED_SEQUENCE == 0 )); then
    export MEGATRON_SWIGLU_USE_CUDAC="${MEGATRON_SWIGLU_USE_CUDAC:-1}"
fi

ep_overlap_arg=""
delay_wgrad_arg=""
if [[ "$ENABLE_EP_OVERLAP" == 1 ]]; then
    if (( NUM_IMAGES != 0 || USE_PACKED_SEQUENCE != 0 || TP != 1 || CP != 1 || PP != 1 ||
          EP < 2 || MTP_NUM_LAYERS != 0 || USE_FSDP != 0 || RECOMPUTE != 0 )) ||
       [[ ${RECOMPUTE_MODE:-none} != none ]]; then
        echo "EP overlap requires fixed-length text, TP=CP=PP=1, EP>1, and MTP/FSDP/recompute off" >&2
        exit 2
    fi
    if [[ -n "$CUDA_GRAPH_MODULES" && ! "$CUDA_GRAPH_MODULES" =~ ^(attn|moe_router|moe_preprocess)(,(attn|moe_router|moe_preprocess))*$ ]]; then
        echo "EP overlap only supports CUDA Graph for attn, moe_router and moe_preprocess" >&2
        exit 2
    fi
    ep_overlap_arg=--overlap-moe-expert-parallel-comm
    [[ "${DELAY_WGRAD:-0}" == 1 ]] && delay_wgrad_arg=--delay-wgrad-compute
fi

gdn_output_norm_arg=""
if [[ "${ENABLE_GDN_GATED_OUTPUT_NORM_FUSION:-0}" == 1 ]]; then
    gdn_output_norm_arg=--gdn-gated-output-norm-fusion
fi
deepep_autotune_arg=""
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
export DEEPEP_NUM_MAX_ICN_PEERS=16
export DEEP_EP_WARMUP_ENABLED=1
export MEGATRON_VISION_FIXED_LENGTH_ATTENTION="${MEGATRON_VISION_FIXED_LENGTH_ATTENTION:-1}"
export PYTORCH_ENABLE_BROADCAST_SPECIALIZATION=1

run_megatron "35ba3b_${SEQ_LEN}seq_${NUM_IMAGES}img_${IMAGE_SIZE_W}x${IMAGE_SIZE_H}_${MBS}mbs_${GA}ga${TAG_SUFFIX:-}" \
    ${ep_overlap_arg:+"$ep_overlap_arg"} ${delay_wgrad_arg:+"$delay_wgrad_arg"} \
    ${gdn_output_norm_arg:+"$gdn_output_norm_arg"} \
    ${deepep_autotune_arg:+"$deepep_autotune_arg"} ${EXTRA_ARGS:-}
