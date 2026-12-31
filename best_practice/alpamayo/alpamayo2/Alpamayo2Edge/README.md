# Alpamayo 2 Edge joint driving SFT on M890

Follow the [pinned Edge recipe](https://github.com/NVlabs/alpamayo-recipes/tree/3676cab55a1ea8f33cd0629b3dbe2d235b04e0f6/recipes/alpamayo2edge_sft) for the release checkpoint, six-camera PAI data and event split. Set `DATA` to an absolute directory containing `edge/config.json` and its weights, `pai/clip_index.parquet` and the PAI archives, plus `nav_cot_train.json` and `nav_cot_val.json` from the annotation preparation script. The native task uses navigation, reasoning text and trajectory supervision. See the [four-card measurements](../../README.md) for short-run results.

Run from the repository root on an idle eight-card host.

```bash
docker build -f dockers/Dockerfile.AlpamayoSFT --build-arg RECIPE=alpamayo2edge_sft -t sail-edge:m890 .
entry=$PWD/best_practice/alpamayo/alpamayo2/Alpamayo2Edge
devices=()
for d in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu{0..7}; do devices+=(--device "$d"); done
mkdir -p "$PWD/runs"
run_edge() {
  docker run --rm "${devices[@]}" --shm-size=96g --ulimit memlock=-1:-1 \
    -v "${DATA:?}:/data:ro" -v "$entry:/recipe:ro" -v "$PWD/runs:/runs" \
    -e MODEL_DIR=/data/edge -e PAI_DIR=/data/pai -e OUTPUT_DIR="/runs/$1" \
    -e PAI_TASK="${PAI_TASK:-nav_cot}" -e TRAIN_ANNOTATIONS=/data/nav_cot_train.json \
    -e VAL_ANNOTATIONS=/data/nav_cot_val.json sail-edge:m890 bash /recipe/train.sh "${@:2}"
}
run_edge native
```

For unannotated PAI data use `PAI_TASK=trajectory run_edge trajectory` with the upstream train and validation chunks. The prompt and objective change. Compare only like tasks. For a two-update smoke run append `trainer.max_steps=2 trainer.logging_steps=1 trainer.eval_on_start=false trainer.eval_strategy=no trainer.save_strategy=no` and use a fresh output name. Restore the evaluation and checkpoint defaults for accuracy measurements. The default effective batch is 64 with BF16, ZeRO-3, eight cards and eight accumulation steps.
