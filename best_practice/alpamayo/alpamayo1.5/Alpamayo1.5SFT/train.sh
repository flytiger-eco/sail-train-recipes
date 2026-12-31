#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?}" "${OUTPUT_DIR:?}"
cd "${RECIPES_ROOT:-/opt/sft/source}/recipes/alpamayo1_5_sft"
stage=${STAGE:-1}
case "$stage" in
  1) model=("model.checkpoint_path=$MODEL_DIR" "trainer.deepspeed=$PWD/configs/deepspeed/zero2.json")
     if [[ -n ${PROCESSOR_DIR:-} ]]; then model+=("model.vlm_name_or_path=$PROCESSOR_DIR"); fi ;;
  2) model=("model.pretrained_model_name_or_path=$MODEL_DIR"
            "model.stage1_vlm_checkpoint_path=${STAGE1_CKPT:?}") ;;
  *) echo 'STAGE must be 1 or 2' >&2; exit 2 ;;
esac
[[ -s "$MODEL_DIR/config.json" ]] || { echo 'Missing checkpoint config' >&2; exit 1; }
task=${TASK:-nav}
case "$task" in
  nav)
    [[ -s "${ANNOTATIONS:?}" && -s "${PAI_DIR:?}/clip_index.parquet" ]] ||
      { echo 'Check navigation annotations and PAI index' >&2; exit 1; }
    data=("data.train_dataset.local_dir=$PAI_DIR" "data.val_dataset.local_dir=$PAI_DIR"
          "data.train_dataset.annotations_path=$ANNOTATIONS" "data.val_dataset.annotations_path=$ANNOTATIONS") ;;
  lingoqa)
    [[ "$stage" = 1 && -s "${LINGOQA_DIR:?}/train.parquet" && -s "$LINGOQA_DIR/val.parquet" ]] ||
      { echo 'LingoQA needs Stage 1 and both prepared splits' >&2; exit 1; }
    data=("data.train_dataset.data_root=$LINGOQA_DIR" "data.val_dataset.data_root=$LINGOQA_DIR") ;;
  *) echo 'TASK must be nav or lingoqa' >&2; exit 2 ;;
esac
# Transformers constructs a default config while saving. Resolve that config's
# processor locally too, without modifying the release or the source checkout.
if [[ -n ${PROCESSOR_DIR:-} ]]; then
  [[ -s "$PROCESSOR_DIR/config.json" && "$PROCESSOR_DIR" = /* && "$OUTPUT_DIR" = /* ]] ||
    { echo 'Use absolute paths and a complete local processor' >&2; exit 1; }
  mkdir -p "$OUTPUT_DIR"
  cd "$(mktemp -d "$OUTPUT_DIR/launch.XXXXXXXX")"
  mkdir Qwen
  ln -s "$PROCESSOR_DIR" Qwen/Qwen3-VL-8B-Instruct
  if [[ "$stage" = 2 && -n ${COSMOS_PROCESSOR_DIR:-} ]]; then
    mkdir nvidia
    ln -s "$COSMOS_PROCESSOR_DIR" nvidia/Cosmos-Reason2-8B
  fi
fi
exec python -m torch.distributed.run --standalone --nproc_per_node "${CARDS:-8}" -m alpamayo1_5_sft.train_hf \
  --config-path pkg://alpamayo1_5_sft/configs --config-name "sft_stage${stage}_$task" \
  "${model[@]}" "paths.output_dir=$OUTPUT_DIR" "${data[@]}" "$@"
