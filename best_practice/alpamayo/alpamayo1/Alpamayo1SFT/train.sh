#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?}" "${PAI_DIR:?}" "${OUTPUT_DIR:?}"
cd "${RECIPES_ROOT:-/opt/sft/source}/recipes/alpamayo1_sft"
[[ -s "$MODEL_DIR/config.json" && -s "$PAI_DIR/clip_index.parquet" ]] ||
  { echo 'Check R1 model directory and PAI index' >&2; exit 1; }
stage=${STAGE:-1}
case "$stage" in
  1) model=("model.checkpoint_path=$MODEL_DIR" "trainer.deepspeed=$PWD/configs/deepspeed/zero2.json")
     if [[ -n ${PROCESSOR_DIR:-} ]]; then model+=("model.vlm_name_or_path=$PROCESSOR_DIR"); fi ;;
  2) model=("model.pretrained_model_name_or_path=$MODEL_DIR"
            "model.stage1_vlm_checkpoint_path=${STAGE1_CKPT:?}") ;;
  *) echo 'STAGE must be 1 or 2' >&2; exit 2 ;;
esac
if [[ -n ${PROCESSOR_DIR:-} ]]; then
  [[ -s "$PROCESSOR_DIR/config.json" && "$PROCESSOR_DIR" = /* && "$OUTPUT_DIR" = /* ]] ||
    { echo 'Use absolute paths and a complete local processor' >&2; exit 1; }
  mkdir -p "$OUTPUT_DIR"
  cd "$(mktemp -d "$OUTPUT_DIR/launch.XXXXXXXX")"
  mkdir Qwen
  ln -s "$PROCESSOR_DIR" Qwen/Qwen3-VL-8B-Instruct
fi
exec python -m torch.distributed.run --standalone --nproc_per_node "${CARDS:-8}" -m alpamayo1_sft.train_hf \
  --config-path pkg://alpamayo1_sft/configs --config-name "sft_stage${stage}" \
  "${model[@]}" "paths.output_dir=$OUTPUT_DIR" \
  "data.train_dataset.local_dir=$PAI_DIR" "data.val_dataset.local_dir=$PAI_DIR" "$@"
