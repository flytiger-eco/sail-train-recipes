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
USE_FSDP_DEFAULT=0
# The Bridge benchmark disables MTP before it constructs the model.
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-0}"
LR="${LR:-5e-6}"
MIN_LR="${MIN_LR:-5e-7}"
LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-200}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-300000}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.033}"
MANUAL_GC_INTERVAL="${MANUAL_GC_INTERVAL:-100}"
EVAL_INTERVAL="${EVAL_INTERVAL:-0}"
EVAL_ITERS="${EVAL_ITERS:-0}"
LOG_PARAMS_NORM="${LOG_PARAMS_NORM:-0}"
# The DeepEP legacy buffer (flex backend) fails across nodes on this image:
# Buffer.runtime.sync raises HGGC_ERROR_INVALID_VALUE on the first MoE
# dispatch of both CP=1 and CP>1 cells. The plain all-to-all dispatcher is
# the path the 122B cells already train on; headwise keeps the GDN
# context-parallel path off the deadlocking chunkwise schedule.
DISPATCHER="${DISPATCHER:-alltoall}"
LINEAR_CP_MODE="${LINEAR_CP_MODE:-headwise}"
MOE_DISPATCHER_BACKEND="${MOE_DISPATCHER_BACKEND:-deepep}"
MOE_ROUTER_LOAD_BALANCING_TYPE="${MOE_ROUTER_LOAD_BALANCING_TYPE:-global_aux_loss}"
FORCE_LOAD_BALANCING="${FORCE_LOAD_BALANCING:-1}"

source "$(dirname "${BASH_SOURCE[0]}")/internal/common.sh"
apply_megatron_env

run_megatron "35ba3b_${SEQ_LEN}seq_${NUM_IMAGES}img_${IMAGE_SIZE_W}x${IMAGE_SIZE_H}_${MBS}mbs_${GA}ga${TAG_SUFFIX:-}" \
    ${EXTRA_ARGS:-}
