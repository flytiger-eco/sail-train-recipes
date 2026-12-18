#!/usr/bin/env bash
# Opt-in M890P text benchmarks. Delegate model construction to the usual launcher.
set -e
case "${MODEL_VARIANT:-}" in
    2b|4b|9b) export NNODES=1 ;;
    27b|35b_a3b) export NNODES=2 ;;
    *) echo "Set MODEL_VARIANT to 2b, 4b, 9b, 27b or 35b_a3b" >&2; exit 2 ;;
esac
case "${SEQ_LEN:-}" in
    8192|16384|32768) export CP=$((SEQ_LEN / 8192)) ;;
    *) echo "Set SEQ_LEN to 8192, 16384 or 32768" >&2; exit 2 ;;
esac

unset BEST_LANG
export NPROC_PER_NODE=8 CP_COMM_TYPE=p2p LINEAR_CP_MODE=chunkwise
export DATASET_PROVIDER=mock NUM_IMAGES=0 USE_PACKED_SEQUENCE=0 MTP_NUM_LAYERS=0
export TP=1 PP=1 EP=1 ETP=1 MBS=1 GA=8 USE_FSDP=0
export ENABLE_EP_OVERLAP=0 ENABLE_GDN_GATED_OUTPUT_NORM_FUSION=0
export ENABLE_CUDA_GRAPH=0 CUDA_GRAPH_MODULES="" EXTRA_ARGS=""
export PROFILE=off SAVE_CHECKPOINT=0 TRAIN_ITERS=20 LOG_INTERVAL=1
export TAG_SUFFIX="_tuned_text${TAG_SUFFIX:-}"

if [[ $MODEL_VARIANT == 27b ]]; then
    export USE_FSDP=1
    if (( CP > 1 )); then TP=2; fi
elif [[ $MODEL_VARIANT == 35b_a3b ]]; then
    export EP=8 DEEPEP_NUM_MAX_ICN_PEERS=8 DEEP_EP_WARMUP_ENABLED=1
fi

if (( CP == 1 )); then
    case "$MODEL_VARIANT" in
        2b|4b|9b) ENABLE_CUDA_GRAPH=1; CUDA_GRAPH_MODULES=attn ;;
    esac
    case "$MODEL_VARIANT" in
        2b) MBS=4; GA=2 ;;
        4b) MBS=2; GA=4 ;;
        35b_a3b) ENABLE_EP_OVERLAP=1; ENABLE_GDN_GATED_OUTPUT_NORM_FUSION=1 ;;
    esac
    case "$MODEL_VARIANT" in
        2b|9b|27b) EXTRA_ARGS="--gdn-gated-output-norm-fusion" ;;
    esac
else
    # The standard SAIL launcher only enables FLA cross entropy at CP1.
    EXTRA_ARGS="--cross-entropy-loss-fusion --cross-entropy-fusion-impl fla"
    case "$MODEL_VARIANT/$CP" in
        4b/2|9b/4) export CP_COMM_TYPE=a2a ;;
        27b/4) export CP_COMM_TYPE=all_gather; EXTRA_ARGS="" ;;
    esac
fi

exec bash "$(dirname "${BASH_SOURCE[0]}")/tune_${MODEL_VARIANT}.sh"
