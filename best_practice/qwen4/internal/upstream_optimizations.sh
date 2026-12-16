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
}
