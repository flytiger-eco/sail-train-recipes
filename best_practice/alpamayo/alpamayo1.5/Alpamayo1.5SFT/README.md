# Alpamayo 1.5 navigation SFT on M890

This launcher runs [NVIDIA's navigation example](https://github.com/NVlabs/alpamayo-recipes/tree/3676cab55a1ea8f33cd0629b3dbe2d235b04e0f6/recipes/alpamayo1_5_sft). The 20 examples exercise overfitting and checkpoint transfer. They cannot measure generalization. See the [four-card measurements](../../README.md) for short-run results.

From the repository root, set `DATA` to an absolute directory containing the NVIDIA 1.5 release in `release`, the Qwen3-VL-8B-Instruct processor in `processor`, and [nav_demo_samples.json](https://github.com/NVlabs/alpamayo1.5/blob/main/notebooks/nav_demo_samples.json). Use the linked recipe to download the 19 PAI chunks into `pai` with all four camera streams, calibration and egomotion. The first 19 sequential chunks will not cover those events.

For offline Stage 2, put the Cosmos-Reason2-8B processor files in `$DATA/cosmos`. Keep the same absolute container paths during conversion and training so links to release shards resolve.

```bash
docker build -f dockers/Dockerfile.AlpamayoSFT --build-arg RECIPE=alpamayo1_5_sft -t sail-nav:m890 .
docker run --rm -v "${DATA:?}:/data" sail-nav:m890 python /opt/sft/source/scripts/convert_checkpoint.py \
  to-a1 --input /data/release --output /data/converted
entry=$PWD/best_practice/alpamayo/alpamayo1.5/Alpamayo1.5SFT
devices=()
for d in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu{0..7}; do devices+=(--device "$d"); done
mkdir -p "$PWD/runs"
run_nav() {
  docker run --rm "${devices[@]}" --shm-size=96g --ulimit memlock=-1:-1 \
    -v "$DATA:/data:ro" -v "$entry:/recipe:ro" -v "$PWD/runs:/runs" \
    -e PAI_DIR=/data/pai -e ANNOTATIONS=/data/nav_demo_samples.json \
    -e MODEL_DIR=/data/converted -e PROCESSOR_DIR=/data/processor \
    -e COSMOS_PROCESSOR_DIR=/data/cosmos \
    -e TASK="${TASK:-nav}" -e LINGOQA_DIR=/data/lingoqa \
    -e STAGE="$1" -e OUTPUT_DIR="/runs/$2" -e STAGE1_CKPT="${STAGE1_CKPT:-}" \
    sail-nav:m890 bash /recipe/train.sh "${@:3}"
}
run_nav 1 stage1
```

For the separate LingoQA visual question answering example, prepare `train.parquet`, `val.parquet` and the associated images under `$DATA/lingoqa` using the upstream guide. Run `TASK=lingoqa run_nav 1 vqa`. This task has only a Stage 1 configuration and no measured training result here.

Choose a Stage 1 checkpoint with exported VLM weights. Set the path as seen inside the container, for example `export STAGE1_CKPT=/runs/stage1/checkpoint-500`. Then run `run_nav 2 stage2`. Stage 1 uses ZeRO-2 and Stage 2 freezes the VLM. For a launch check use `run_nav 1 smoke ++trainer.max_steps=2 trainer.logging_steps=1`. Keep smoke outputs separate because this shortens the scheduler budget.
