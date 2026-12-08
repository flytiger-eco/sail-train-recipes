#!/usr/bin/env bash
# Shared PPU environment for the Qwen3.8-Flash-Next core-CLI recipes.
#
# The upstream example scripts (examples/qwen4exp/) set their own
# CUDA_DEVICE_MAX_CONNECTIONS and PYTORCH_CUDA_ALLOC_CONF; this file only adds
# the PPU kernel switches that were part of every validated run, and checks the
# Megatron-LM-for-sail checkout.
set -uo pipefail

MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-/workspace/Megatron-LM-for-sail}"

apply_ppu_env() {
    export PYTORCH_ENABLE_PPU_FLEX_FLASH_ATTENTION="${PYTORCH_ENABLE_PPU_FLEX_FLASH_ATTENTION:-1}"
    export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT="${PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT:-1}"
    export NVTE_USE_CUTLASS_GROUPED_GEMM="${NVTE_USE_CUTLASS_GROUPED_GEMM:-1}"
    export NVTE_GG_ALLOW_FP32_ACCUM="${NVTE_GG_ALLOW_FP32_ACCUM:-1}"
    export NVTE_CUTLASS3_INCLUDE_DIR="${NVTE_CUTLASS3_INCLUDE_DIR:-/usr/local/lib/python3.12/site-packages/include/cutlass3}"
}

check_megatron_checkout() {
    # The vendored tuned miles kernel only exists on the pinned Qwen3.8 commit
    # 4e7d388 (and in dev once PR #52 merges); pretrain_hybrid.py alone does
    # not prove the checkout carries the QSA sparse backends.
    local entry="$MEGATRON_LM_PATH/pretrain_hybrid.py"
    local miles="$MEGATRON_LM_PATH/megatron/core/transformer/experimental_attention_variant/ops/miles_qsa_block_sparse_attn.py"
    if [ ! -f "$entry" ] || [ ! -f "$miles" ]; then
        echo "MEGATRON_LM_PATH=$MEGATRON_LM_PATH does not carry the Qwen4-Exp/QSA support." >&2
        echo "Check out the pinned Qwen3.8 commit:" >&2
        echo "  git clone https://github.com/flytiger-eco/Megatron-LM-for-sail $MEGATRON_LM_PATH" >&2
        echo "  git -C $MEGATRON_LM_PATH checkout 4e7d388b683fdf85098f3eb85bc190486251f4aa" >&2
        return 2
    fi
}

# qsa_backend_args BACKEND -> appends the QSA flags for BACKEND to QSA_ARGS and
# exports MCORE_QSA_SPARSE_BACKEND when a sparse backend is selected.
#   miles_triton  default; the PPU-tuned miles Triton kernel (vendored in the branch)
#   ppu_fa3       the QSA-enabled flash_attn_3 wheel (external artifact, install first)
#   dense         full attention through TE (no sparse kernel; 256E/8-GPU/8K OOMs)
qsa_backend_args() {
    local backend="$1"
    QSA_ARGS=()
    case "$backend" in
        miles_triton|ppu_fa3)
            export MCORE_QSA_SPARSE_BACKEND="$backend"
            QSA_ARGS+=( --qsa-use-sparse-attention )
            ;;
        dense)
            unset MCORE_QSA_SPARSE_BACKEND || true
            ;;
        *)
            echo "QSA_BACKEND must be miles_triton, ppu_fa3 or dense (got '$backend')" >&2
            return 2
            ;;
    esac
    # The CuTe fused indexer loss needs Blackwell; the layout impl is the PPU path.
    QSA_ARGS+=( --qsa-indexer-loss-impl "${LOSS_IMPL:-layout}" )
}
