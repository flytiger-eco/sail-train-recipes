#!/usr/bin/env bash
#
# Variable-length SFT tuning for Qwen3.5-VL 35B-A3B (MoE) — LLaVA-NeXT-Data
# In-batch packing / THD + vlm_step; GBS = MBS * DP * GA.
# Run on both nodes with the same MASTER_ADDR and RANK=0 or RANK=1.
# For an asys capture, also set ENABLE_ASYS=1 and PROFILE_RANGE=20,20.
# Logs: $LOG_DIR/<tag>/train_node<RANK>.log; TensorBoard: $OUTPUT_DIR/<tag>/.

set -uo pipefail

if [[ "${TUNE_DRY_RUN:-0}" == 1 ]]; then
    echo "TUNE_DRY_RUN is only supported by the benchmark launchers. SFT was not started." >&2
    exit 2
fi

SCRIPT_DIR_LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR_LOCAL}/varlen_runtime.sh"

# ─── User config ────────────────────────────────────────────────────────────
MODEL_SIZE="35b_a3b"
OUTPUT_DIR="${OUTPUT_DIR:-${PPU_RECIPES_ROOT}/output/llava_next_35b_a3b}"
LOG_DIR="${LOG_DIR:-${PPU_RECIPES_ROOT}/logs}"
NPROC="${NPROC:-8}"
NNODES="${NNODES:-2}"
if (( NNODES > 1 )) && [[ -d /sys/class/net/eth0 ]]; then
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
fi
RANK="${RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-29501}"
TRAIN_ITERS="${TRAIN_ITERS:-24}"
LOG_INTERVAL="${LOG_INTERVAL:-1}"

DATA_DIR="${DATA_DIR:-/cpfs/datasets/llava-next-data/json}"
SCHEMA_ADAPTER="${SCHEMA_ADAPTER:-none}"
SEQ_LEN="${SEQ_LEN:-8192}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEFAULT_CHECKPOINT_NAME="Qwen3.5-35B-A3B"
if [[ "${ENABLE_FSDP:-1}" == "1" ]]; then
    DEFAULT_CHECKPOINT_NAME="Qwen3.5-35B-A3B-fsdp_dtensor_ep16"
fi
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-${PPU_RECIPES_ROOT}/output/megatron_checkpoints/${DEFAULT_CHECKPOINT_NAME}}"
# Real MBS12 packs may exceed 8192 tokens; align sequences without enforcing a fixed pack width.
PAD_TO_MAX_LENGTH="${PAD_TO_MAX_LENGTH:-0}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
SAVE_INTERVAL="${SAVE_INTERVAL:-0}"

RECOMPUTE_MODE="${RECOMPUTE_MODE:-none}"

TP="${TP:-1}"
PP="${PP:-1}"
CP="${CP:-1}"
MBS="${MBS:-12}"
GA="${GA:-8}"
DYNAMIC_CP="${DYNAMIC_CP:-1}"
MAX_SEQLEN_PER_RANK="${MAX_SEQLEN_PER_RANK:-10240}"

DCP_ARGS=()
DCP_TAG=""
case "$DYNAMIC_CP" in
    0) ;;
    1)
        DCP_ARGS=(--enable-global-batch-packing --dynamic-cp
                  --min-dynamic-cp "${MIN_DYNAMIC_CP:-1}"
                  --max-seqlen-per-rank "$MAX_SEQLEN_PER_RANK")
        DCP_TAG="_dcp1"
        ;;
    *) echo "DYNAMIC_CP must be 0 or 1" >&2; exit 2 ;;
esac

ENABLE_FSDP="${ENABLE_FSDP:-1}"
FSDP_SHARDING_STRATEGY="${FSDP_SHARDING_STRATEGY:-optim_grads}"
FSDP_ARGS=()
case "$ENABLE_FSDP" in
    1) FSDP_ARGS=(--enable-fsdp --fsdp-sharding-strategy "$FSDP_SHARDING_STRATEGY") ;;
    0) ;;
    *) echo "ENABLE_FSDP must be 0 or 1" >&2; exit 2 ;;
esac
TE_ARGS="--cross-entropy-fusion-impl te"
EXTRA_ARGS="${EXTRA_ARGS:-$TE_ARGS}"

ENABLE_ASYS="${ENABLE_ASYS:-0}"
PROFILE_RANGE="${PROFILE_RANGE:-20,20}"

SCRIPT="${SCRIPT_DIR_LOCAL}/train_qwen35_varlen.py"
TORCHRUN="python -m torch.distributed.run"

MOE_DISPATCHER_TYPE="${MOE_DISPATCHER_TYPE:-alltoall}"
# Keep expert exchange on one node for the two validated long-context ZeRO-2 runs.
# EP4 needs more weight memory than EP16, so keep other workloads on the old default.
if [[ "$NNODES:$NPROC:$TP:$PP:$CP" == 2:8:1:1:1 &&
      "$RECOMPUTE_MODE:${MOE_FORCE_LB:-0}:$PAD_TO_MAX_LENGTH" == none:0:0 &&
      "$ENABLE_FSDP:$FSDP_SHARDING_STRATEGY:$MOE_DISPATCHER_TYPE" == 1:optim_grads:alltoall &&
      "$MBS:$GA:$DYNAMIC_CP:${MIN_DYNAMIC_CP:-1}:$MAX_SEQLEN_PER_RANK" == 12:2:1:1:8192 &&
      ( "$SEQ_LEN" == 16384 || "$SEQ_LEN" == 32768 ) ]]; then
    EP="${EP:-4}"
else
    EP="${EP:-16}"
fi
MOE_FORCE_LB="${MOE_FORCE_LB:-0}"
CONV_MODE="${CONV_MODE:-pip}"

# This script runs SFT only; missing pretrained weights must not silently trigger random initialization.
CHECKPOINT_OK=0
if [[ -d "$PRETRAINED_CHECKPOINT" ]]; then
    if [[ -f "$PRETRAINED_CHECKPOINT/latest_checkpointed_iteration.txt" ]]; then
        CHECKPOINT_OK=1
    elif [[ -f "$PRETRAINED_CHECKPOINT/config.json" && -f "$PRETRAINED_CHECKPOINT/model.safetensors.index.json" ]]; then
        # Bridge can initialize from local HF weights and save a separate Megatron checkpoint.
        CHECKPOINT_OK=1
    fi
fi
if [[ "$CHECKPOINT_OK" == "0" ]]; then
    echo "SFT requires a valid PRETRAINED_CHECKPOINT: $PRETRAINED_CHECKPOINT" >&2
    exit 2
fi

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# ─── Helper ─────────────────────────────────────────────────────────────────
# run_exp <tag> <tp> <pp> <cp> <ep> <mbs> <ga> [extra_args...]
run_exp() {
    local tag="$1"; shift
    local tp="$1"; shift
    local pp="$1"; shift
    local cp="$1"; shift
    local ep="$1"; shift
    local mbs="$1"; shift
    local ga="$1"; shift
    local extra_args=("$@")

    local world=$((NPROC * NNODES))
    if (( world % (tp * pp * cp) != 0 )); then
        echo "WORLD_SIZE=$world must be divisible by tp*pp*cp=$((tp * pp * cp))" >&2
        exit 2
    fi

    # With ETP=1, expert rank topology is independent of dense TP; do not multiply TP into the EP constraint.
    if (( world % (ep * pp) != 0 )); then
        echo "WORLD_SIZE=$world must be divisible by ETP*EP*PP=$((ep * pp)) with ETP=1" >&2
        exit 2
    fi
    local dp=$((world / (tp * pp * cp)))
    local gbs=$((mbs * dp * ga))
    local log_dir="${LOG_DIR}/${tag}"
    mkdir -p "$log_dir"
    local log_file="${log_dir}/train_node${RANK}.log"

    echo ""
    echo "════════════════════════════════════════════════════════"
    echo "  EXP : ${tag}"
    echo "  MODEL: qwen3.5-vl-${MODEL_SIZE}  DATA: ${DATA_DIR}"
    echo "  SEQ=${SEQ_LEN}  MBS=${mbs}  GA=${ga}  GBS=${gbs}  DP=${dp}  TP=${tp}  PP=${pp}  CP=${cp}  EP=${ep}"
    echo "  EXTRA: ${extra_args[*]:-}"
    echo "  LOG : ${log_file}"
    echo "  OUT : ${OUTPUT_DIR}/${tag}"
    echo "════════════════════════════════════════════════════════"

    local -a recompute_args=()
    case "$RECOMPUTE_MODE" in
        full) recompute_args+=(--enable-full-recompute) ;;
        selective) recompute_args+=(--enable-recompute) ;;
        none) recompute_args+=(--disable-recompute) ;;
        *) echo "RECOMPUTE_MODE must be full|selective|none" >&2; exit 2 ;;
    esac

    local -a moe_args=(--moe-dispatcher-type "$MOE_DISPATCHER_TYPE")
    # A dispatcher supplied in EXTRA_ARGS can specify its own overlap setting.
    if [[ "$MOE_DISPATCHER_TYPE" == "alltoall" &&
          " ${extra_args[*]} " != *" --moe-dispatcher-type"* &&
          " ${extra_args[*]} " != *" moe_dispatcher_type="* ]]; then
        moe_args+=(--moe-shared-expert-overlap)
    fi
    if [[ "$MOE_FORCE_LB" == "1" ]]; then
        moe_args+=(--moe-force-load-balancing)
    fi

    local -a sp_args=()
    if (( tp > 1 )); then
        sp_args+=(--enable-sp)
    fi

    local -a entry_args=("$SCRIPT")
    if [[ "${CONFIG_CHECK:-0}" != 1 ]] && (( NNODES > 1 )); then
        entry_args=("$SCRIPT_DIR_LOCAL/varlen_worker.py" "$SCRIPT")
    fi
    if [[ "$ENABLE_ASYS" != "1" && -n "${CAPTURE_WORKER_WRAPPER:-}" ]]; then
        entry_args=("$CAPTURE_WORKER_WRAPPER" --worker-script "$SCRIPT")
    fi
    local -a cmd=(
        $TORCHRUN
        --nproc_per_node="$NPROC"
        --nnodes="$NNODES"
        --rdzv-backend=static
        --node-rank="$RANK"
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}"
        --max-restarts=0
        "${entry_args[@]}"
        "${TUNED_VARLEN_ARGS[@]}"
        --model-size "$MODEL_SIZE"
        --data "$DATA_DIR"
        --schema-adapter "$SCHEMA_ADAPTER"
        --seq-length "$SEQ_LEN"
        --mbs "$mbs"
        --ga "$ga"
        --train-iters "$TRAIN_ITERS"
        --tp "$tp" --pp "$pp" --cp "$cp" --ep "$ep" --etp 1
        --log-interval "$LOG_INTERVAL"
        --num-workers "$NUM_WORKERS"
        --output-dir "${OUTPUT_DIR}/${tag}"
        --save-interval "$SAVE_INTERVAL"
        "${recompute_args[@]}"
        "${sp_args[@]}"
        "${moe_args[@]}"
        "${FSDP_ARGS[@]}"
        "${extra_args[@]}"
    )
    if [[ -n "$PRETRAINED_CHECKPOINT" ]]; then
        cmd+=(--pretrained-checkpoint "$PRETRAINED_CHECKPOINT")
    fi

    [[ "${CONFIG_CHECK:-0}" == 1 ]] && cmd+=(--config-check)
    printf '%q ' "${cmd[@]}" > "$log_dir/command.txt"
    printf '\n' >> "$log_dir/command.txt"
    if [[ "${PRINT_COMMAND_ONLY:-0}" == 1 ]]; then
        printf '%q ' "${cmd[@]}"; printf '\n'
        return 0
    fi

    set +e
    if [[ "$ENABLE_ASYS" == "1" ]]; then
        MODEL_PROFILE_RANGE="$PROFILE_RANGE" \
            prof.sh "$log_dir/${tag}_$(hostname)" "${cmd[@]}" 2>&1 | tee "$log_file"
    else
        "${cmd[@]}" 2>&1 | tee "$log_file"
    fi
    exit_code=${PIPESTATUS[0]}

    if [[ $exit_code -ne 0 ]]; then
        echo "[WARN] ${tag} FAILED (exit ${exit_code}), continuing sweep..."
        echo "TUNE_STATUS: FAILED exit=${exit_code}" >> "$log_file"
    else
        echo "TUNE_STATUS: OK" >> "$log_file"
    fi

    sleep 5
    return "$exit_code"
}

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
ENABLE_COPY_ENGINE="${ENABLE_COPY_ENGINE:-0}"
case "$ENABLE_COPY_ENGINE" in
    1)
        export NCCL_CTA_POLICY=2
        export PCCL_CE_ENABLE_RS=1
        ;;
    0)
        export NCCL_CTA_POLICY=0x1
        export PCCL_CE_ENABLE_RS=0
        ;;
    *)
        echo "ENABLE_COPY_ENGINE must be 0 or 1" >&2
        exit 2
        ;;
esac
export ENABLE_COPY_ENGINE
export NCCL_GRAPH_REGISTER=0
export MEGATRON_LOGGING_LEVEL=20
export NVTE_CPU_OFFLOAD_V1=1
export UB_SKIPMC=1
export NVTE_USE_CUTLASS_GROUPED_GEMM=1
export NVTE_USE_CUTLASS_GROUPED_GEMM_RTC="${NVTE_USE_CUTLASS_GROUPED_GEMM_RTC:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PPU_RECIPES_ROOT}/triton_cache}"
export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT="${PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT:-1}"
export PYTORCH_ENABLE_BROADCAST_SPECIALIZATION=1
# PPU's Inductor backend stalls compiling the first backward graph, so the
# variable-length path runs eager for now. Re-enable when tuning throughput.
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
# Model snapshots live on CPFS. Bridge lock files and the dataset cache need a writable HF_HOME.
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-/cpfs/models}/hub}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

# cuDNN normalization graphs fail for these shapes; use native TE kernels.
export NVTE_NORM_FWD_USE_CUDNN="${NVTE_NORM_FWD_USE_CUDNN:-0}"
export NVTE_NORM_BWD_USE_CUDNN="${NVTE_NORM_BWD_USE_CUDNN:-0}"
export DEEPEP_NUM_MAX_ICN_PEERS=16
export MEGATRON_VISION_FIXED_LENGTH_ATTENTION="${MEGATRON_VISION_FIXED_LENGTH_ATTENTION:-1}"
export DEEP_EP_WARMUP_ENABLED=1

CONV_ARGS=()
case "$CONV_MODE" in
    pip) ;;
    triton) CONV_ARGS=(--disable-causal-conv1d) ;;
    *) echo "CONV_MODE must be pip or triton" >&2; exit 2 ;;
esac

MODE="sft"
PAD_ARGS=()
case "$PAD_TO_MAX_LENGTH" in
    0) PAD_ARGS=(--no-pad-to-max-length); PAD_TAG="nopad" ;;
    1) PAD_TAG="padmax" ;;
    *) echo "PAD_TO_MAX_LENGTH must be 0 or 1" >&2; exit 2 ;;
esac
DIST_TAG="ddp"
if [[ "$ENABLE_FSDP" == "1" ]]; then
    DIST_TAG="fsdp_${FSDP_SHARDING_STRATEGY}"
fi

run_exp "llava_next_${MODEL_SIZE}_${MODE}_${SEQ_LEN}seq_${MBS}mbs_${GA}ga_tp${TP}_ep${EP}_${DIST_TAG}_${PAD_TAG}_${CONV_MODE}${DCP_TAG}${TAG_SUFFIX}" \
    "$TP" "$PP" "$CP" "$EP" "$MBS" "$GA" \
    --enable-grad-overlap "${PAD_ARGS[@]}" "${CONV_ARGS[@]}" "${DCP_ARGS[@]}" ${EXTRA_ARGS:-}
