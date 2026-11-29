#!/usr/bin/env bash

export OUTPUT_DIR="${OUTPUT_DIR:-./mfu_tuning_122b_fsdp}"
export ENABLE_VISION_OFFLOAD="${ENABLE_VISION_OFFLOAD:-1}"
if [[ "${CP:-1}" == 1 ]]; then
    export ENABLE_GRAD_OVERLAP="${ENABLE_GRAD_OVERLAP:-1}"
    export ENABLE_DEEPEP_AUTOTUNE="${ENABLE_DEEPEP_AUTOTUNE:-1}"
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/tune_122b_a10b.sh" "$@"
