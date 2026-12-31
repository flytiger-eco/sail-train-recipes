# Alpamayo R1 10B on M890

The [R1 recipe](https://github.com/NVlabs/alpamayo-recipes/tree/3676cab55a1ea8f33cd0629b3dbe2d235b04e0f6/recipes/alpamayo1_sft) trains the VLM with ZeRO-2, then trains the trajectory expert with the VLM frozen. Use the original R1 release and the four-camera PAI dataset. The default split uses chunks 0–98 for training and 99 for validation. Place the model, Qwen3-VL-8B-Instruct processor and data under `$DATA/{r1,processor,pai}`.

The tested image shares the 1.5 model dependency and exposes R1 from the pinned source tree via PYTHONPATH. It uses the SDK PyTorch 2.10 stack and DeepSpeed 0.19.1 in place of the R1 lockfile's 0.18.2.

```bash
docker build -f dockers/Dockerfile.AlpamayoSFT --build-arg RECIPE=alpamayo1_5_sft -t sail-nav:m890 .
entry=$PWD/best_practice/alpamayo/alpamayo1/Alpamayo1SFT
mkdir -p "$PWD/runs"
devices=()
for d in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu{0..3}; do devices+=(--device "$d"); done
run_r1() {
  docker run --rm "${devices[@]}" --shm-size=80g --ulimit memlock=-1:-1 \
    -v "${DATA:?}:/data:ro" -v "$entry:/recipe:ro" -v "$PWD/runs:/runs" \
    -e CARDS=4 -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 \
    -e MODEL_DIR=/data/r1 -e PROCESSOR_DIR=/data/processor -e PAI_DIR=/data/pai \
    -e STAGE="$1" -e OUTPUT_DIR="/runs/$2" -e STAGE1_CKPT="${STAGE1_CKPT:-}" \
    sail-nav:m890 bash /recipe/train.sh "${@:3}"
}
short=(++trainer.max_steps=12 ++trainer.disable_tqdm=true trainer.logging_steps=1
       trainer.gradient_accumulation_steps=1 trainer.dataloader_num_workers=2
       trainer.save_steps=12 ++trainer.save_only_model=true
       data.train_dataset.chunk_ids=0-1 data.val_dataset.chunk_ids=1-2)
run_r1 1 r1-vlm "${short[@]}"
STAGE1_CKPT=/runs/r1-vlm/checkpoint-12 run_r1 2 r1-expert "${short[@]}"
```

Use fresh output directories. For the full schedule omit the short overrides, select eight devices and set CARDS=8. Set STAGE1_CKPT to the actual exported checkpoint. The short run uses a global batch of four, still in warmup. See the [measurement notes](../../README.md).
