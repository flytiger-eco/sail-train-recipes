#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?}" "${PAI_DIR:?}" "${OUTPUT_DIR:?}"
cd "${RECIPES_ROOT:-/opt/sft/source}/recipes/alpamayo2edge_sft"
[[ -s "$MODEL_DIR/config.json" && -s "$PAI_DIR/clip_index.parquet" ]] ||
  { echo 'Check Edge checkpoint and PAI index' >&2; exit 1; }
config=sft_joint
data=("data.train_dataset.local_dir=$PAI_DIR" "data.val_dataset.local_dir=$PAI_DIR")
case "${PAI_TASK:-nav_cot}" in
  trajectory) ;;
  nav|cot|nav_cot)
    config+=_${PAI_TASK:-nav_cot}
    [[ -s "${TRAIN_ANNOTATIONS:?}" && -s "${VAL_ANNOTATIONS:?}" ]] ||
      { echo 'Missing annotation split' >&2; exit 1; }
    [[ ! "$TRAIN_ANNOTATIONS" -ef "$VAL_ANNOTATIONS" ]] ||
      { echo 'Use separate train and validation files' >&2; exit 1; }
    data+=("data.train_dataset.annotations_path=$TRAIN_ANNOTATIONS"
           "data.val_dataset.annotations_path=$VAL_ANNOTATIONS") ;;
  *) echo 'PAI_TASK must be trajectory, nav, cot or nav_cot' >&2; exit 2 ;;
esac
exec python -m torch.distributed.run --standalone --nproc_per_node "${CARDS:-8}" -m alpamayo2edge_sft.train_hf \
  --config-path pkg://alpamayo2edge_sft/configs --config-name "$config" \
  "model.pretrained_model_name_or_path=$MODEL_DIR" "${data[@]}" \
  "trainer.deepspeed=$PWD/configs/deepspeed/zero3.json" "paths.output_dir=$OUTPUT_DIR" \
  "hydra.run.dir=$OUTPUT_DIR/hydra" "$@"
