#!/usr/bin/env bash

build_training_args() {
    TRAINING_ARGS=(
        --optimizer adam --micro-batch-size "$MBS" --global-batch-size "$GBS" --seq-length "$SEQ_LEN"
        --bf16 --transformer-impl transformer_engine --enable-experimental
        --lr "${LR:-1e-5}" --min-lr "${MIN_LR:-1e-6}" --lr-decay-style constant
        --weight-decay 0.1 --clip-grad 1.0
        --train-iters "$TRAIN_ITERS" --log-interval 1 --log-memory-interval 1 --log-throughput
        --eval-iters 0 --eval-interval 1000
    )
    case "$BENCH_MODE" in
        1)
            [[ -z ${DATA_PATH:-} && -z ${TOKENIZER_MODEL:-} ]] ||
                die "Set BENCH_MODE=0 to use a dataset and tokenizer"
            TRAINING_ARGS+=(--mock-data --moe-router-force-load-balancing --moe-aux-loss-coeff 0
                            --tokenizer-type NullTokenizer --vocab-size "$VOCAB_SIZE")
            ;;
        0)
            TRAINING_ARGS+=(--data-path "${DATA_PATH:?set the indexed dataset prefix}"
                            --tokenizer-type HuggingFaceTokenizer --tokenizer-model "${TOKENIZER_MODEL:?set tokenizer}"
                            --moe-aux-loss-coeff 0.001)
            if [[ -n ${DATA_CACHE_PATH:-} ]]; then
                TRAINING_ARGS+=(--data-cache-path "$DATA_CACHE_PATH")
            fi
            ;;
        *) die "BENCH_MODE must be 0 or 1" ;;
    esac
}
