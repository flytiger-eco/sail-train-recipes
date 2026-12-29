#!/usr/bin/env bash
#
# MFU tuning for Qwen3.5-VL 27B (dense) — Megatron-LM-for-sail path
#
# Usage:
#   bash tune_27b.sh
#
# Two nodes, TP=1, DP=16, MBS 1 x GA 8 (global batch 128), with Megatron-FSDP
# sharding parameters and optimizer state across the DP ranks. TE CUDA graphs
# stay off by default (CUDA_GRAPH_MODULES=attn to opt in).
#
# Data shape: the mock provider does not resize, so 1920x1080 is snapped to
# 1920x1088. Two images occupy 4080 merged tokens and fit SEQ_LEN=4096;
# four occupy 8160 and fit SEQ_LEN=8192, matching the old HF processor grid.
#
# Launch the same command on both nodes; only RANK differs.
# Results are saved under $OUTPUT_DIR/<tag>/train_node<RANK>.log

OUTPUT_DIR_DEFAULT="./mfu_tuning_27b_vlm"
NNODES_DEFAULT=2
MASTER_PORT_DEFAULT=29501
HF_MODEL_DEFAULT="Qwen/Qwen3.5-27B"

MODEL_VARIANT="${MODEL_VARIANT:-27b}"
TP_WAS_SET=${TP:+x}
TP="${TP:-2}"
EP="${EP:-1}"
PP="${PP:-1}"
CP="${CP:-1}"
MBS="${MBS:-1}"
GA="${GA:-8}"
NUM_IMAGES="${NUM_IMAGES:-2}"
IMAGE_SIZE_W="${IMAGE_SIZE_W:-1920}"
IMAGE_SIZE_H="${IMAGE_SIZE_H:-1080}"
IMAGE_SEQ_LENGTH="${IMAGE_SEQ_LENGTH:-8192}"
SEQ_LEN="${SEQ_LEN:-4096}"
ENABLE_VISION_CP="${ENABLE_VISION_CP:-0}"
USE_FSDP_DEFAULT=1
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-0}"

# Apply the measured layout after resolving any explicit legacy topology.
apply_recipe_parallel_defaults() {
    [[ "$QWEN35_RUNTIME" == sail && -z "$TP_WAS_SET" && -z "${BEST_LANG:-}" &&
       "$DATASET_PROVIDER" == mock && "$MODEL_VARIANT" == 27b ]] || return 0
    (( USE_PACKED_SEQUENCE == 0 && CP == 1 && PP == 1 && USE_FSDP == 1 )) || return 0
    case "$SEQ_LEN/$NUM_IMAGES" in
        4096/0|8192/0) TP=1 ;;
        4096/2|8192/4)
            if (( IMAGE_SIZE_W == 1920 && (IMAGE_SIZE_H == 1080 || IMAGE_SIZE_H == 1088) )); then
                TP=1
            fi ;;
    esac
}

source "$(dirname "${BASH_SOURCE[0]}")/internal/common.sh"
apply_megatron_env

run_megatron "27b_${SEQ_LEN}seq_${NUM_IMAGES}img_${IMAGE_SIZE_W}x${IMAGE_SIZE_H}_${MBS}mbs_${GA}ga${TAG_SUFFIX:-}" \
    ${EXTRA_ARGS:-}
