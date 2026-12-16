#!/usr/bin/env bash
# Shared checkout checks and Flash-specific PPU settings for Qwen4.
MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-/workspace/Megatron-LM-for-sail}"

apply_ppu_env() {
    export PYTORCH_ENABLE_PPU_FLEX_FLASH_ATTENTION="${PYTORCH_ENABLE_PPU_FLEX_FLASH_ATTENTION:-1}"
    export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT="${PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT:-1}"
    export NVTE_USE_CUTLASS_GROUPED_GEMM="${NVTE_USE_CUTLASS_GROUPED_GEMM:-1}"
    export NVTE_GG_ALLOW_FP32_ACCUM="${NVTE_GG_ALLOW_FP32_ACCUM:-1}"
    export NVTE_CUTLASS3_INCLUDE_DIR="${NVTE_CUTLASS3_INCLUDE_DIR:-/usr/local/lib/python3.12/site-packages/include/cutlass3}"
}

check_megatron_checkout() {
    local kernels="$MEGATRON_LM_PATH/megatron/core/ops/attention/qsa/kernels"
    if [[ ! -f "$MEGATRON_LM_PATH/pretrain_hybrid.py" ]]; then
        echo "Missing pretrain_hybrid.py in $MEGATRON_LM_PATH" >&2
        return 2
    fi
    [[ $1 == triton ]] || return 0
    if [[ ! -f "$kernels/adapter.py" || ! -f "$kernels/block_sparse_attention.py" ]]; then
        echo "Missing Triton QSA in $MEGATRON_LM_PATH. Use MCore f65944f2 or later." >&2
        return 2
    fi
    # Older kernels clipped token offsets before converting them to tile IDs.
    if grep -Fq '.clamp(min=0, max=limit) // bk' "$kernels/block_sparse_attention.py"; then
        echo "Apply the QSA tile-index correction before training (MCore #104)." >&2
        return 2
    fi
}

# qsa_backend_args BACKEND -> appends the QSA flags for BACKEND to QSA_ARGS and
# exports MCORE_QSA_SPARSE_BACKEND when a sparse backend is selected.
#   triton        default PPU block-sparse kernel
#   ppu_fa3       the QSA-enabled flash_attn_3 wheel (external artifact, install first)
#   dense         full attention through TE (no sparse kernel; 256E/8-GPU/8K OOMs)
qsa_backend_args() {
    local backend="$1"
    QSA_ARGS=()
    case "$backend" in
        triton|ppu_fa3)
            export MCORE_QSA_SPARSE_BACKEND="$backend"
            QSA_ARGS+=( --qsa-use-sparse-attention )
            ;;
        dense)
            unset MCORE_QSA_SPARSE_BACKEND || true
            ;;
        *)
            echo "QSA_BACKEND must be triton, ppu_fa3 or dense (got '$backend')" >&2
            return 2
            ;;
    esac
    # The CuTe fused indexer loss needs Blackwell; the layout impl is the PPU path.
    QSA_ARGS+=( --qsa-indexer-loss-impl "${LOSS_IMPL:-layout}" )
}
