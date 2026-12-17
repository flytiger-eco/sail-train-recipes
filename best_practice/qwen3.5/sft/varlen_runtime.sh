#!/usr/bin/env bash
# Shared paths and worker arguments for the real-data Qwen3.5 SFT scripts.
PPU_RECIPES_ROOT="${PPU_RECIPES_ROOT:-$(cd "${SCRIPT_DIR_LOCAL}/../../../.." && pwd)}"
if [[ -z "${VIRTUAL_ENV:-}" && -r /opt/qwen35-te218/bin/activate ]]; then
    source /opt/qwen35-te218/bin/activate
fi
if [[ -z "${NCCL_HOME:-}" && -r /usr/local/pccl/envsetup.sh ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" LIBRARY_PATH="${LIBRARY_PATH:-}"
    source /usr/local/pccl/envsetup.sh
fi
if [[ -n "${NCCL_HOME:-}" ]]; then
    export CPATH="$NCCL_HOME/include${CPATH:+:$CPATH}"
fi
# The image exports these build-tree paths as well as an installed Python path.
# Drop the baked-in pair so unqualified imports use the container environment.
if [[ "${MEGATRON_CORE_ROOT:-}" == /workspace/Megatron-Bridge/3rdparty/Megatron-LM &&
      "${MEGATRON_BRIDGE_ROOT:-}" == /workspace/Megatron-Bridge ]]; then
    unset MEGATRON_CORE_ROOT MEGATRON_BRIDGE_ROOT
fi
export MEGATRON_CORE_ROOT="${MEGATRON_CORE_ROOT:-}" MEGATRON_BRIDGE_ROOT="${MEGATRON_BRIDGE_ROOT:-}"
if [[ -n "$MEGATRON_CORE_ROOT" || -n "$MEGATRON_BRIDGE_ROOT" ]]; then
    if [[ ! -d "$MEGATRON_CORE_ROOT/megatron/core" || ! -d "$MEGATRON_BRIDGE_ROOT/src/megatron/bridge" ]]; then
        echo "请同时指定有效的 MEGATRON_CORE_ROOT 和 MEGATRON_BRIDGE_ROOT，或将两者留空。" >&2
        exit 2
    fi
    export PYTHONPATH="$MEGATRON_BRIDGE_ROOT:$MEGATRON_CORE_ROOT:$MEGATRON_BRIDGE_ROOT/src:$PPU_RECIPES_ROOT/model_prof${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-/cpfs/models}/hub}"
TUNED_VARLEN_ARGS=(--tuned-varlen)
PACK_PREPARED_CACHE="${PACK_PREPARED_CACHE-/dev/shm/qwen35_te218_paired}"
if [[ -n "$PACK_PREPARED_CACHE" ]]; then
    TUNED_VARLEN_ARGS+=(--prepared-sample-cache "$PACK_PREPARED_CACHE")
fi
