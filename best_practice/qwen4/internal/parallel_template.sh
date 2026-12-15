#!/usr/bin/env bash
# Expert TP is fixed at one. EP partitions the expert weights, not the global batch.
build_parallel_args() {
    local world=$((NNODES * NPROC_PER_NODE))
    local model_parallel=$((TP * PP * CP))
    (( world % model_parallel == 0 )) || die "TP * PP * CP must divide world size"
    (( world % (EP * PP) == 0 && NUM_EXPERTS % EP == 0 )) ||
        die "EP must divide both world size / PP and the number of experts"

    DP=$((world / model_parallel))
    GBS=$((MBS * GA * DP))
    PARALLEL_ARGS=(
        --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size "$PP"
        --expert-model-parallel-size "$EP" --context-parallel-size "$CP"
        --expert-tensor-parallel-size 1
    )
    if (( TP > 1 )); then
        PARALLEL_ARGS+=(--sequence-parallel)
    fi

    if (( NNODES > 1 )); then
        [[ -n ${NODE_RANK:-${RANK:-}} ]] || die "Set NODE_RANK or RANK on each node"
    fi
    NODE_RANK="${NODE_RANK:-${RANK:-0}}"
    [[ $NODE_RANK =~ ^(0|[1-9][0-9]*)$ ]] && (( NODE_RANK < NNODES )) ||
        die "NODE_RANK must be in [0, NNODES)"
    if (( NNODES == 1 )); then
        LAUNCH_ARGS=(--standalone)
    else
        [[ -n ${MASTER_ADDR:-} ]] || die "Set MASTER_ADDR to the rank-0 host"
        LAUNCH_ARGS=(--node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29500}")
    fi
    LAUNCH_ARGS+=(--nnodes "$NNODES" --nproc-per-node "$NPROC_PER_NODE")
}
