#!/usr/bin/env bash

apply_moe_backend() {
    case "$MOE_BACKEND" in
        megamoe)
            (( TP == 1 && EP == 8 && NPROC_PER_NODE == 8 )) ||
                die "MegaMoE preset requires TP1 and EP8 on eight local devices"
            # TE owns dispatch and combine. Do not select a second dispatcher.
            export NVTE_MOE_EP8_FUSED=1
            OPTIMIZATION_ARGS+=(--moe-megakernel-backend te_ppu_rtc)
            if [[ $FUSE_WGRAD == 1 ]]; then
                OPTIMIZATION_ARGS+=(--moe-megakernel-backend-config '{"fuse_wgrad_accumulation":true}'
                                    --accumulate-allreduce-grads-in-fp32)
            fi
            ;;
        deepep)
            [[ $FUSE_WGRAD == 0 ]] || die "FUSE_WGRAD requires megamoe"
            OPTIMIZATION_ARGS+=(--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep
                                --moe-flex-dispatcher-num-sms 36)
            ;;
        *) die "MOE_BACKEND must be megamoe or deepep" ;;
    esac
}

apply_sail_optimizations() {
    QSA_BACKEND="${QSA_BACKEND:-miles_triton}"
    CE_IMPL="${CE_IMPL:-tiled}"
    ENGRAM_LOOKUP="${ENGRAM_LOOKUP:-host}"
    FUSE_WGRAD="${FUSE_WGRAD:-0}"
    GDN_SPLIT_GEMM="${GDN_SPLIT_GEMM:-0}"
    [[ $FUSE_WGRAD == 0 || $FUSE_WGRAD == 1 ]] || die "FUSE_WGRAD must be 0 or 1"
    [[ $GDN_SPLIT_GEMM == 0 || $GDN_SPLIT_GEMM == 1 ]] || die "GDN_SPLIT_GEMM must be 0 or 1"
    [[ $CE_IMPL == native || $CE_IMPL == tiled ]] || die "CE_IMPL must be native or tiled"
    [[ $CE_IMPL != tiled || $TP == 1 ]] || die "Use CE_IMPL=native when TP > 1"

    export PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT="${PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT:-1}"
    export NVTE_USE_CUTLASS_GROUPED_GEMM=1
    export NVTE_GG_ALLOW_FP32_ACCUM=1
    case "$QSA_BACKEND" in
        miles_triton|miles_triton_v2) export MCORE_QSA_SPARSE_BACKEND="$QSA_BACKEND" ;;
        *) die "QSA_BACKEND must be miles_triton or miles_triton_v2" ;;
    esac
    OPTIMIZATION_ARGS+=(
        --qsa-use-sparse-attention --qsa-indexer-loss-impl layout
        --gdn-pre-gated-delta-rule-fusion --gdn-gated-output-norm-fusion
        --cross-entropy-loss-fusion --cross-entropy-fusion-impl "$CE_IMPL"
    )
    # Offloading the Engram table freezes it, including on real data.
    case "$ENGRAM_LOOKUP" in
        host) OPTIMIZATION_ARGS+=(--engram-cpu-offload) ;;
        device|pinned) OPTIMIZATION_ARGS+=(--engram-cpu-offload --engram-cpu-offload-lookup "$ENGRAM_LOOKUP") ;;
        trainable) OPTIMIZATION_ARGS+=(--no-engram-cpu-offload) ;;
        *) die "ENGRAM_LOOKUP must be host, device, pinned or trainable" ;;
    esac
    if [[ $GDN_SPLIT_GEMM == 1 ]]; then
        OPTIMIZATION_ARGS+=(--gdn-split-gemm)
    fi
    apply_moe_backend
}
