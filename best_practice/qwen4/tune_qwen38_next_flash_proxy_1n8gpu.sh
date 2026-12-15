#!/usr/bin/env bash
#
# Qwen3.8-Flash-Next (Qwen4-Exp) proxy preset — one node, eight PPUs.
#
# Assembles the full pretrain_hybrid.py command from the Megatron-LM-for-sail
# checkout (pinned 4e7d388): gated-residual hybrid spec, MTP
# depth 1, Engram/PLE with EP row-sharded tables, QSA with the PPU-tuned miles
# Triton kernel.  No megatron.bridge anywhere; Megatron-LM supplies the model
# implementation, this script supplies the training decisions.
#
# Defaults are the measured shape: 16 Megatron layers (8 decoder blocks),
# 256 experts at EP8 (32 per rank — the same per-rank count as the 48L/512E
# 64-GPU run), MBS1 x GA4 = GBS32, seq 8192, bshd4k, Adam:
#   5.57 s/step, 82.8 TFLOP/s/GPU, 98.6 GB reserved (8x ZW-M890P).
#
# Knobs (env): NNODES NPROC EXPERTS EP GBS MBS SEQ ITERS OPTIMIZER
#              QSA_BACKEND LOSS_IMPL MASTER_PORT LOG_DIR EXTRA_ARGS BENCH_MODE
# QSA_BACKEND: miles_triton (default) | ppu_fa3 (QSA flash_attn_3 wheel) | dense
# BENCH_MODE=1 (default): mock data + forced router load balancing (steady-state
#   benchmark); BENCH_MODE=0 drops both for real training via EXTRA_ARGS.
# Single-node only — the multi-node preset is tune_qwen38_next_flash_full_64gpu.sh.
# EXTRA_ARGS is appended last (Megatron argparse: last wins).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/internal/ppu_env.sh"
apply_ppu_env
check_megatron_checkout || exit $?

# ---- knobs ----
NNODES="${NNODES:-1}"
if [ "$NNODES" -gt 1 ]; then
    echo "proxy preset is single-node-only; use tune_qwen38_next_flash_full_64gpu.sh for NNODES>1" >&2
    exit 2
fi
NPROC="${NPROC:-8}"
EXPERTS="${EXPERTS:-256}"
EP="${EP:-8}"
GBS="${GBS:-32}"
MBS="${MBS:-1}"
SEQ="${SEQ:-8192}"
ITERS="${ITERS:-20}"
OPTIMIZER="${OPTIMIZER:-adam}"
QSA_BACKEND="${QSA_BACKEND:-miles_triton}"
LOSS_IMPL="${LOSS_IMPL:-layout}"
LAYOUT="${LAYOUT:-bshd4k}"
MASTER_PORT="${MASTER_PORT:-29640}"

# Benchmark-only flags; must NOT be unconditional, otherwise real training
# (EXTRA_ARGS --data-path ...) still runs on mock data and a frozen router.
BENCH_MODE="${BENCH_MODE:-1}"
BENCH_ARGS=()
if [ "$BENCH_MODE" = "1" ]; then
    BENCH_ARGS+=( --mock-data --moe-router-force-load-balancing )
fi
LOG_DIR="${LOG_DIR:-$PWD/qwen38_proxy_runs}"
mkdir -p "$LOG_DIR"

# The validated value for this layout; override via env if a layout needs more.
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---- QSA backend ----
qsa_backend_args "$QSA_BACKEND" || exit $?

# ---- data layout ----
# bshd4k is the PPU-validated layout: unpacked BSHD, the real 248320 vocabulary,
# stock TE/fla kernels.  The upstream thd32k layout needs the GB300-only MoK and
# cuDNN QSA kernels and is not supported here.
case "$LAYOUT" in
  bshd4k)
    LAYOUT_ARGS=(
      --vocab-size 248320 --make-vocab-size-divisible-by 1940
      --engram-unigram-vocab-size 248320 --engram-eos-token-id 248044
    )
    ;;
  *)
    echo "LAYOUT must be bshd4k (got '$LAYOUT'); the thd32k layout needs GB300 kernels" >&2
    exit 2
    ;;
esac

# ---- warmup guard (Megatron asserts warmup < decay steps) ----
LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-20}"
if [ "$ITERS" -le "$LR_WARMUP_ITERS" ]; then
    LR_WARMUP_ITERS=$(( ITERS > 1 ? ITERS - 1 : 0 ))
fi

cd "$MEGATRON_LM_PATH" || exit 2

python -m torch.distributed.run \
    --nproc_per_node "$NPROC" --nnodes "$NNODES" --master_port "$MASTER_PORT" \
    pretrain_hybrid.py \
    --hybrid-layer-pattern GEGEGEQEGEGEGEQE/QE \
    --spec megatron.core.models.hybrid.hybrid_layer_specs gated_residual_hybrid_stack_spec \
    --tokenizer-type NullTokenizer \
    --hidden-size 2560 --num-attention-heads 24 --kv-channels 256 --max-position-embeddings 262144 \
    --group-query-attention --num-query-groups 2 --qk-layernorm --attention-output-gate \
    --position-embedding-type rope --rotary-percent 0.25 --rotary-base 10000000 \
    --qsa-indexer-n-heads 4 --qsa-indexer-head-dim 128 --qsa-indexer-budget 2048 \
    --qsa-indexer-compress-ratio 4 --qsa-indexer-loss-coeff 0.01 \
    --linear-conv-kernel-dim 4 --linear-key-head-dim 128 --linear-value-head-dim 128 \
    --linear-num-key-heads 16 --linear-num-value-heads 48 --gdn-output-gate-activation sigmoid \
    --enable-mhc-connections --mhc-connection-variant gated_residual \
    --mhc-num-residual-streams 4 --hc-lowrank 320 \
    --num-experts "$EXPERTS" --moe-ffn-hidden-size 640 --moe-shared-expert-intermediate-size 640 \
    --moe-shared-expert-gate --moe-router-topk 10 --moe-router-score-function softmax \
    --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3 --moe-router-dtype fp32 \
    --moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-permute-fusion \
    --engram-variant qwen --engram-layer-ids 3 --engram-vocab-sizes 1000000 1000000 \
    --engram-max-ngram-order 3 --engram-num-hash-heads 8 --engram-memory-dim 1280 \
    --engram-kernel-size 4 --engram-hash-seed 1234 \
    --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 \
    --normalization RMSNorm --apply-layernorm-1p --norm-epsilon 1e-6 --swiglu \
    --disable-bias-linear --untie-embeddings-and-output-weights \
    --attention-dropout 0.0 --hidden-dropout 0.0 \
    --apply-wd-to-qk-layernorm \
    "${BENCH_ARGS[@]}" \
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
    --expert-model-parallel-size "$EP" --context-parallel-size 1 --expert-tensor-parallel-size 1 \
    --optimizer "$OPTIMIZER" --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather \
    --micro-batch-size "$MBS" --global-batch-size "$GBS" \
    --bf16 --transformer-impl transformer_engine --enable-experimental \
    --cross-entropy-loss-fusion --cross-entropy-fusion-impl native \
    --train-iters "$ITERS" --lr 3.0e-4 --min-lr 3.0e-5 --lr-decay-style cosine \
    --lr-warmup-iters "$LR_WARMUP_ITERS" --lr-warmup-init 0.0 --weight-decay 0.1 --clip-grad 1.0 \
    --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02 --seed 1234 \
    --log-interval 1 --log-memory-interval 1 --log-throughput \
    --eval-interval 100 \
    "${LAYOUT_ARGS[@]}" \
    --seq-length "$SEQ" \
    "${QSA_ARGS[@]}" \
    ${EXTRA_ARGS:-}
