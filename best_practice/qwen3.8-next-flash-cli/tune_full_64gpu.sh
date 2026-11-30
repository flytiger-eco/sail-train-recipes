#!/usr/bin/env bash
#
# Qwen3.8-Flash-Next full 48-layer / 512-expert body — 8 nodes x 8 PPUs (64 GPUs).
#
# Assembles the full pretrain_hybrid.py command from the Megatron-LM-for-sail
# checkout (branch feat/qwen38-next-flash).  Defaults follow the upstream
# weights-only resume shape (Muon on 16x4 GB300, EP64) adapted to a PPU-feasible
# TP2/EP16 layout; the first PPU run is a validation run — activations are
# ~130 GiB at any EP, so check the layout before scaling up.
#
# Knobs (env): NNODES NPROC TP EP SP GA MBS SEQ ITERS LR MINLR OPTIMIZER
#              QSA_BACKEND LOSS_IMPL LOAD MASTER_ADDR MASTER_PORT NODE_RANK
#              LOG_DIR EXTRA_ARGS BENCH_MODE
# QSA_BACKEND: miles_triton (default) | ppu_fa3 | dense
# LOAD: dist checkpoint dir (weights only) to continue from a converted HF checkpoint.
# BENCH_MODE=1 (default): mock data + forced router load balancing — the
#   steady-state benchmark shape; BENCH_MODE=0 drops both flags for real
#   training (supply --data-path and friends via EXTRA_ARGS).
# Multi-node: launch one instance per node; only NODE_RANK (or RANK) differs.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/internal/ppu_env.sh"
apply_ppu_env
check_megatron_checkout || exit $?

# ---- knobs ----
NNODES="${NNODES:-8}"
NPROC="${NPROC:-8}"
TP="${TP:-2}"
EP="${EP:-16}"
PP="${PP:-1}"
CP="${CP:-1}"
GA="${GA:-64}"
MBS="${MBS:-1}"
SEQ="${SEQ:-8192}"
ITERS="${ITERS:-50}"
LR="${LR:-1e-5}"
MINLR="${MINLR:-1e-6}"
OPTIMIZER="${OPTIMIZER:-adam}"
QSA_BACKEND="${QSA_BACKEND:-miles_triton}"
LOSS_IMPL="${LOSS_IMPL:-layout}"
LOAD="${LOAD:-}"

# Benchmark-only flags; must NOT be unconditional, otherwise real training
# (EXTRA_ARGS --data-path ...) still runs on mock data and a frozen router.
BENCH_MODE="${BENCH_MODE:-1}"
BENCH_ARGS=()
if [ "$BENCH_MODE" = "1" ]; then
    BENCH_ARGS+=( --mock-data --moe-router-force-load-balancing )
fi
MASTER_ADDR="${MASTER_ADDR:?set MASTER_ADDR to the rank-0 node address}"
MASTER_PORT="${MASTER_PORT:-29500}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
LOG_DIR="${LOG_DIR:-$PWD/qwen38_full_runs}"
mkdir -p "$LOG_DIR"

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---- layout ----
WORLD=$(( NNODES * NPROC ))
if [ "$(( WORLD % (TP * PP * CP) ))" -ne 0 ]; then
    echo "world ${WORLD} must be divisible by TP${TP} x PP${PP} x CP${CP} = $(( TP * PP * CP ))" >&2
    exit 2
fi
DP=$(( WORLD / (TP * PP * CP) ))
if [ "$(( DP % EP ))" -ne 0 ]; then
    echo "EP=$EP must divide DP=$DP (world/(TP*PP*CP))" >&2
    exit 2
fi
GBS=$(( MBS * GA * DP ))
SEQ="${SEQ:-8192}"

QSA_ARGS=()
SP_ARGS=()
if [ "$TP" -gt 1 ]; then
    SP_ARGS+=( --sequence-parallel )
fi

qsa_backend_args "$QSA_BACKEND" || exit $?

# ---- checkpoint load (converted HF, weights only) ----
LOAD_ARGS=()
if [ -n "$LOAD" ]; then
    LOAD_ARGS=( --load "$LOAD" --no-load-optim --no-load-rng --finetune --ckpt-format torch_dist )
fi

# 12 x GEGEGEQE = 48 layers, plus a /QE MTP segment.
PATTERN=""
for _ in $(seq 12); do PATTERN="${PATTERN}GEGEGEQE"; done
PATTERN="${PATTERN}/QE"

cd "$MEGATRON_LM_PATH" || exit 2

python -m torch.distributed.run \
    --nproc_per_node "$NPROC" --nnodes "$NNODES" --node_rank "$NODE_RANK" \
    --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
    pretrain_hybrid.py \
    --hybrid-layer-pattern "$PATTERN" \
    --spec megatron.core.models.hybrid.hybrid_layer_specs gated_residual_hybrid_stack_spec \
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model Qwen/Qwen3.8-Flash-Next \
    --make-vocab-size-divisible-by 1940 \
    --hidden-size 2560 --num-attention-heads 24 --kv-channels 256 \
    --max-position-embeddings 262144 \
    --group-query-attention --num-query-groups 2 --qk-layernorm --attention-output-gate \
    --position-embedding-type rope --rotary-percent 0.25 --rotary-base 10000000 \
    --qsa-indexer-n-heads 4 --qsa-indexer-head-dim 128 --qsa-indexer-budget 2048 \
    --qsa-indexer-compress-ratio 4 --qsa-indexer-loss-coeff 0.01 \
    --linear-conv-kernel-dim 4 --linear-key-head-dim 128 --linear-value-head-dim 128 \
    --linear-num-key-heads 16 --linear-num-value-heads 48 --gdn-output-gate-activation sigmoid \
    --enable-mhc-connections --mhc-connection-variant gated_residual \
    --mhc-num-residual-streams 4 --hc-lowrank 320 \
    --num-experts 512 --moe-ffn-hidden-size 640 --moe-shared-expert-intermediate-size 640 \
    --moe-shared-expert-gate --moe-router-topk 10 --moe-router-score-function softmax \
    --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3 --moe-router-dtype fp32 \
    --moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-permute-fusion \
    --engram-variant qwen --engram-layer-ids 3 --engram-vocab-sizes 20000000 20000000 \
    --engram-max-ngram-order 3 --engram-num-hash-heads 8 --engram-memory-dim 1280 \
    --engram-kernel-size 4 --engram-unigram-vocab-size 248320 \
    --engram-hash-seed 1234 --engram-eos-token-id 248044 \
    --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 \
    --normalization RMSNorm --apply-layernorm-1p --norm-epsilon 1e-6 --swiglu \
    --disable-bias-linear --untie-embeddings-and-output-weights \
    --attention-dropout 0.0 --hidden-dropout 0.0 \
    --apply-wd-to-qk-layernorm \
    "${BENCH_ARGS[@]}" \
    --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size "$PP" \
    --expert-model-parallel-size "$EP" --context-parallel-size "$CP" --expert-tensor-parallel-size 1 \
    --optimizer "$OPTIMIZER" --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather \
    --micro-batch-size "$MBS" --global-batch-size "$GBS" \
    --bf16 --transformer-impl transformer_engine --enable-experimental \
    --cross-entropy-loss-fusion --cross-entropy-fusion-impl native \
    --lr "$LR" --min-lr "$MINLR" --lr-decay-style constant --weight-decay 0.1 --clip-grad 1.0 \
    --train-iters "$ITERS" --log-interval 1 --log-memory-interval 1 --log-throughput \
    --eval-iters 0 --eval-interval 1000 \
    --seq-length "$SEQ" \
    "${SP_ARGS[@]+"${SP_ARGS[@]}"}" \
    "${QSA_ARGS[@]}" \
    "${LOAD_ARGS[@]+"${LOAD_ARGS[@]}"}" \
    ${EXTRA_ARGS:-}

# For a real pretraining run, override via EXTRA_ARGS (placeholders for ~200 B tokens):
#   --lr 3.0e-4 --min-lr 3.0e-5 --lr-decay-style cosine --lr-warmup-iters 2000 \
#   --lr-warmup-init 0.0 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02 \
#   --save <ckpt_dir> --load <ckpt_dir> --save-interval 500 --ckpt-format torch_dist \
#   --dist-ckpt-optim-fully-reshardable --exit-duration-in-mins 230
#
# Layout sizing: activations are ~130 GiB at any EP; parameters + optimizer are
# 5.05 B replicated + 172 B/EP sharded at 16 bytes per sharded parameter with Adam
# (expert-DP is 1 at EP=world/TP).  EP32 measured 251 GiB on GB300 and does not fit
# once the ~42 GiB of NCCL/all-to-all/context memory outside the allocator is
# counted — size the PPU layout accordingly before scaling up.
