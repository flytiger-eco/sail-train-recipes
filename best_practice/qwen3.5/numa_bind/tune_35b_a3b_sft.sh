#!/usr/bin/env bash
#
# Single-node 8x M890 SFT recipe for Qwen3.6-35B-A3B (ms-swift 4.5.0 +
# Megatron-Core 0.19.2 + TE 2.16.1 + flash_attn_3 3.0.0, zero source patches)
# with automatic NUMA-local dual-CCD CPU/memory binding.
#
# Run inside the sdk2.2.1 container after installing dependencies with
# install_deps.sh.
#
# Usage:
#   MODEL_PATH=/data/models/Qwen3.6-35B-A3B \
#   DATA_DIR=/data/sft-qwen36/data/OpenThoughts-114k/data \
#   bash tune_35b_a3b_sft.sh
#
# Environment (all overridable):
#   WS                   Workspace root (default: /data/sft-qwen36)
#   MODEL_PATH           Local HF directory for Qwen3.6-35B-A3B (required)
#   DATA_DIR             Directory containing OpenThoughts-114k *.parquet shards
#   RUN_ROOT             Root directory for per-run logs/output/triton cache
#   TRAIN_ITERS          Number of training steps (default: 30)
#   MICRO_BATCH_SIZE     Per-rank micro-batch size (default: 2)
#   GLOBAL_BATCH_SIZE    Global batch size (default: 128)
#   MAX_LENGTH           Maximum sequence length (default: 15000)
#   TP_SIZE / PP_SIZE / EP_SIZE / ETP_SIZE  Parallelism sizes (default: 2/1/2/1)
#   SEED                 Random seed (default: 42)
#   NUMA_BIND            auto | static | none | /path/to/wrapper.sh (default: auto)
#   NUMA_OMP_THREADS     Override auto-detected physical-core OMP_NUM_THREADS
#   CUDA_VISIBLE_DEVICES Visible PPU list (default: 0,1,2,3,4,5,6,7)
#   NPROC_PER_NODE       Local worker count (default: 8)
#   MASTER_ADDR / MASTER_PORT  Rendezvous endpoint (default: 127.0.0.1:29510)
#   EXTRA_ARGS           Extra CLI flags appended to swift.cli._megatron.sft
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)"

WS="${WS:-/data/sft-qwen36}"
MODEL_PATH="${MODEL_PATH:-/data/models/Qwen3.6-35B-A3B}"
DATA_DIR="${DATA_DIR:-${WS}/data/OpenThoughts-114k/data}"
RUN_ROOT="${RUN_ROOT:-${WS}/sft-runs}"

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TRAIN_ITERS="${TRAIN_ITERS:-30}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
MAX_LENGTH="${MAX_LENGTH:-15000}"
TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-2}"
ETP_SIZE="${ETP_SIZE:-1}"
SEED="${SEED:-42}"

# Select binding wrapper.
NUMA_BIND="${NUMA_BIND:-auto}"
WRAPPER_CMD=()
case "${NUMA_BIND}" in
  auto)
    WRAPPER="${SCRIPT_DIR}/numa_wrapper_auto.sh"
    [[ -x "${WRAPPER}" ]] || { printf 'ERROR: Wrapper not executable: %s\n' "${WRAPPER}" >&2; exit 2; }
    WRAPPER_CMD=("${WRAPPER}")
    ;;
  static)
    WRAPPER="${SCRIPT_DIR}/numa_wrapper_static.sh"
    [[ -x "${WRAPPER}" ]] || { printf 'ERROR: Wrapper not executable: %s\n' "${WRAPPER}" >&2; exit 2; }
    WRAPPER_CMD=("${WRAPPER}")
    ;;
  none)
    ;;
  *)
    [[ -x "${NUMA_BIND}" ]] || { printf 'ERROR: Custom NUMA_BIND wrapper not executable: %s\n' "${NUMA_BIND}" >&2; exit 2; }
    WRAPPER_CMD=("${NUMA_BIND}")
    ;;
esac

# Preflight checks.
[[ -f "${MODEL_PATH}/config.json" ]] || {
  printf 'ERROR: Model config not found: %s/config.json\n' "${MODEL_PATH}" >&2
  exit 2
}

shopt -s nullglob
shards=("${DATA_DIR}"/*.parquet)
(( ${#shards[@]} > 0 )) || {
  printf 'ERROR: No parquet files in %s (run prepare_data.sh first)\n' "${DATA_DIR}" >&2
  exit 2
}

# PPU SDK & PCCL environment.
# Official envsetup.sh scripts reference LD_LIBRARY_PATH / LIBRARY_PATH without defaults.
set +u
# shellcheck disable=SC1091
[[ -r /usr/local/PPU_SDK/envsetup.sh ]] && source /usr/local/PPU_SDK/envsetup.sh
# shellcheck disable=SC1091
[[ -r /usr/local/pccl/envsetup.sh ]] && source /usr/local/pccl/envsetup.sh
set -u

export UMD_PLATFORM_TYPE=1
export HGGC_DRIVER_CANDIDATE=UMD
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29510}"

# OMP_NUM_THREADS is set automatically per rank by numa_wrapper_auto.sh to the
# allocated physical core count (override via NUMA_OMP_THREADS). Never set
# OMP_PLACES / OMP_PROC_BIND globally so helper threads and DataLoader workers
# do not inherit a narrow single-core mask.
export KMP_BLOCKTIME=1
unset OMP_PLACES OMP_PROC_BIND

export TORCH_COMPILE_DISABLE=1
export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1
export NVTE_USE_CUTLASS_GROUPED_GEMM=1

# Isolated per-run directory & cold Triton cache.
mkdir -p "${RUN_ROOT}"
RUN_DIR=$(mktemp -d "${RUN_ROOT}/sft.XXXXXX")
export TRITON_CACHE_DIR="${RUN_DIR}/triton"
mkdir -p "${TRITON_CACHE_DIR}"

SFT_ENTRY=$(python3 -c 'from importlib.util import find_spec; s = find_spec("swift.cli._megatron.sft"); print(s.origin if s else "")')
[[ -n "${SFT_ENTRY}" && -f "${SFT_ENTRY}" ]] || {
  echo "ERROR: swift.cli._megatron.sft not found (run install_deps.sh first)" >&2
  exit 2
}

printf '[tune_35b_a3b_sft] RUN_DIR=%s NUMA_BIND=%s ITERS=%s NPROC=%s\n' \
  "${RUN_DIR}" "${NUMA_BIND}" "${TRAIN_ITERS}" "${NPROC_PER_NODE}"

EXTRA_CLI=()
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_CLI <<< "${EXTRA_ARGS}"
fi

torchrun --nnodes=1 --node_rank=0 --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
  --no-python "${WRAPPER_CMD[@]}" python3 -u "${SFT_ENTRY}" \
  --model "${MODEL_PATH}" \
  --dataset "${shards[@]}" \
  --split_dataset_ratio 0.01 \
  --add_non_thinking_prefix true \
  --loss_scale ignore_empty_think \
  --torch_dtype bfloat16 \
  --tensor_model_parallel_size "${TP_SIZE}" \
  --pipeline_model_parallel_size "${PP_SIZE}" \
  --expert_model_parallel_size "${EP_SIZE}" \
  --expert_tensor_parallel_size "${ETP_SIZE}" \
  --sequence_parallel true \
  --attention_backend flash \
  --recompute_granularity full \
  --recompute_method uniform \
  --recompute_num_layers 1 \
  --cross_entropy_loss_fusion true \
  --cross_entropy_fusion_impl te \
  --micro_batch_size "${MICRO_BATCH_SIZE}" \
  --global_batch_size "${GLOBAL_BATCH_SIZE}" \
  --max_length "${MAX_LENGTH}" \
  --group_by_length true \
  --finetune true \
  --freeze_llm false \
  --freeze_vit true \
  --freeze_aligner true \
  --check_model false \
  --lr 1e-4 \
  --lr_warmup_fraction 0.2 \
  --min_lr 1e-6 \
  --seed "${SEED}" \
  --train_iters "${TRAIN_ITERS}" \
  --logging_steps 1 \
  --eval_steps 100 \
  --save_steps 9999 \
  --no_save_optim true \
  --report_to tensorboard \
  --use_vllm false \
  --dataloader_num_workers 2 \
  --dataset_num_proc 8 \
  --agent_template qwen3_coder \
  --padding_free false \
  --moe_permute_fusion true \
  --moe_grouped_gemm true \
  --moe_shared_expert_overlap true \
  --moe_token_dispatcher_type flex \
  --moe_enable_deepep true \
  --moe_router_dtype fp32 \
  --megatron_extra_kwargs '{"moe_router_fusion": true}' \
  --optimizer_cpu_offload true \
  --output_dir "${RUN_DIR}/output" \
  "${EXTRA_CLI[@]}" \
  2>&1 | tee "${RUN_DIR}/train.log"
