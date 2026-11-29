#!/usr/bin/env bash

export OUTPUT_DIR="${OUTPUT_DIR:-./mfu_tuning_122b_fsdp}"
export ENABLE_VISION_OFFLOAD="${ENABLE_VISION_OFFLOAD:-1}"
export ENABLE_GRAD_OVERLAP_DEFAULT=1
export ENABLE_DEEPEP_AUTOTUNE_DEFAULT=1
exec bash "$(dirname "${BASH_SOURCE[0]}")/tune_122b_a10b.sh" "$@"
