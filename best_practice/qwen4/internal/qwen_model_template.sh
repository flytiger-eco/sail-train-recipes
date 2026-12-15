#!/usr/bin/env bash
# Each group contains three GDN blocks, one QSA block and four expert blocks.
build_model_args() {
    local pattern="" i
    for ((i = 0; i < 10; ++i)); do pattern+=GEGEGEQE; done
    NUM_EXPERTS=256
    VOCAB_SIZE=248320
    MODEL_ARGS=(
        --hybrid-layer-pattern "$pattern"
        --spec megatron.core.models.hybrid.hybrid_layer_specs gated_residual_hybrid_stack_spec
        --make-vocab-size-divisible-by 1940
        --hidden-size 2048 --num-attention-heads 16 --kv-channels 256
        --max-position-embeddings 1048576
        --group-query-attention --num-query-groups 2 --qk-layernorm --attention-output-gate
        --position-embedding-type rope --rotary-percent 0.25 --rotary-base 10000000
        --qsa-indexer-n-heads 4 --qsa-indexer-head-dim 128 --qsa-indexer-budget 2048
        --qsa-indexer-compress-ratio 4 --qsa-indexer-loss-coeff 0.01
        --linear-conv-kernel-dim 4 --linear-key-head-dim 128 --linear-value-head-dim 128
        --linear-num-key-heads 16 --linear-num-value-heads 32 --gdn-output-gate-activation sigmoid
        --enable-mhc-connections --mhc-connection-variant gated_residual
        --mhc-num-residual-streams 4 --hc-lowrank 256
        --num-experts "$NUM_EXPERTS" --moe-ffn-hidden-size 512 --moe-shared-expert-intermediate-size 512
        --moe-shared-expert-gate --moe-router-topk 8 --moe-router-score-function softmax
        --moe-router-load-balancing-type aux_loss --moe-router-dtype fp32
        --engram-variant qwen --engram-layer-ids 3 --engram-vocab-sizes 10000000 10000000
        --engram-max-ngram-order 3 --engram-num-hash-heads 8 --engram-memory-dim 1024
        --engram-kernel-size 4 --engram-unigram-vocab-size "$VOCAB_SIZE"
        --engram-hash-seed 1234 --engram-eos-token-id 248044
        --mtp-num-layers 0 --normalization RMSNorm --apply-layernorm-1p --norm-epsilon 1e-6
        --swiglu --disable-bias-linear --untie-embeddings-and-output-weights
        --attention-dropout 0.0 --hidden-dropout 0.0 --apply-wd-to-qk-layernorm
    )
}
