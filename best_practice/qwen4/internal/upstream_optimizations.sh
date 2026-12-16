#!/usr/bin/env bash

apply_upstream_optimizations() {
    export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    OPTIMIZATION_ARGS=(
        --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
        --moe-router-fusion --moe-grouped-gemm --moe-permute-fusion
        --manual-gc --manual-gc-interval 1
    )

    # Bound activation memory for the two-node 8K DeepEP preset.
    if [[ $SEQ_LEN == 8192 && $MOE_BACKEND == deepep ]] &&
        (( NNODES == 2 && NPROC_PER_NODE == 8 && EP == 16 && TP == 1 && PP == 1 && CP == 1 )); then
        OPTIMIZATION_ARGS+=(
            --recompute-granularity full --recompute-method block --recompute-num-layers 12
            --qsa-indexer-loss-chunk 1024
        )
    fi
}
