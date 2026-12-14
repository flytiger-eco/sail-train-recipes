#!/usr/bin/env bash
#
# Idempotent dataset preparation for Qwen3.6-35B-A3B SFT (OpenThoughts-114k).
#
# Usage (inside container):
#   WS=/data/sft-qwen36 bash prepare_data.sh
#   HF_ENDPOINT=https://hf-mirror.com WS=/data/sft-qwen36 bash prepare_data.sh
#
# Environment (all overridable):
#   WS           Workspace root directory (default: /data/sft-qwen36)
#   DATASET_DIR  Local dataset root (default: ${WS}/data/OpenThoughts-114k)
#   DATA_DIR     Directory holding *.parquet shards (default: ${DATASET_DIR}/data)
#   MAX_WORKERS  Concurrent download workers for hf CLI (default: 4)
#   HF_ENDPOINT  Optional Hugging Face mirror URL
set -euo pipefail

WS="${WS:-/data/sft-qwen36}"
DATASET_DIR="${DATASET_DIR:-${WS}/data/OpenThoughts-114k}"
DATA_DIR="${DATA_DIR:-${DATASET_DIR}/data}"
MAX_WORKERS="${MAX_WORKERS:-4}"

mkdir -p "${DATASET_DIR}"

shopt -s nullglob
existing=("${DATA_DIR}"/*.parquet)
if (( ${#existing[@]} >= 6 )); then
  printf '[prepare_data] Found %d parquet shards in %s; skipping download.\n' \
    "${#existing[@]}" "${DATA_DIR}"
else
  command -v hf >/dev/null 2>&1 || { echo "ERROR: hf CLI not found in PATH" >&2; exit 2; }
  printf '[prepare_data] Downloading open-thoughts/OpenThoughts-114k -> %s\n' "${DATASET_DIR}"
  hf download open-thoughts/OpenThoughts-114k \
    --repo-type dataset \
    --local-dir "${DATASET_DIR}" \
    --max-workers "${MAX_WORKERS}"
fi

shards=("${DATA_DIR}"/*.parquet)
if (( ${#shards[@]} == 0 )); then
  printf 'ERROR: No parquet shards found in %s after download\n' "${DATA_DIR}" >&2
  exit 1
fi

ls -lh "${DATA_DIR}"/*.parquet
du -sh "${DATASET_DIR}"
printf '[prepare_data] Ready: DATA_DIR=%s (%d shards)\n' "${DATA_DIR}" "${#shards[@]}"
