# Qwen4-35B-A3B on M890

Run five BF16 training steps on eight M890 cards with 4,096-token synthetic sequences.
This experimental benchmark needs no dataset, tokenizer or pretrained weights. It saves no checkpoints.

[Two nodes](../../docs/qwen4/35b.md#two-nodes) · [4K results](../../docs/qwen4/35b.md#4k-results) · [Configuration](../../docs/qwen4/35b.md#configuration) · [Support status](https://github.com/flytiger-eco/sail-train-recipes/issues/45)

## Preview with Git and Bash

```bash
git clone --branch dev --single-branch https://github.com/flytiger-eco/sail-train-recipes.git
cd sail-train-recipes
TUNE_DRY_RUN=1 bash best_practice/qwen4/tune_35b_a3b.sh
```

This prints the [launch command](tune_35b_a3b.sh) without starting workers.
Look for `DP=8 GA=64 GBS=512 MOE_BACKEND=megamoe`.

## Environment

Use a dedicated host with peer access across all eight cards, Docker BuildKit and
access to `pkg.flytiger-eco.com`. Build the [standalone image](../../dockers/Dockerfile.Qwen4)
from the repository root, then open a privileged shell.

```bash
docker build -f dockers/Dockerfile.Qwen4 -t ppu-qwen4:M890 .
docker run -it --privileged --network host --ipc host --init \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /etc/environment:/etc/environment:ro \
  -v "$PWD:/workspace/sail-train-recipes" \
  -w /workspace/sail-train-recipes/best_practice/qwen4 \
  -e UMD_PLATFORM_TYPE=1 -e HGGC_DRIVER_CANDIDATE=UMD \
  -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=1 \
  --entrypoint /bin/bash ppu-qwen4:M890
```

## Launch

Inside the container, initialize PCCL and start the single-node benchmark.

```bash
source /usr/local/pccl/envsetup.sh
bash tune_35b_a3b.sh
```

The first step can take several minutes while kernels compile. Check for five completed
iterations, finite loss and zero skipped steps in
`best_practice/qwen4/qwen4_runs/megamoe_ep8_s4096_gbs512/train_node0.log`
on the host. Set `OUTPUT_DIR` to keep logs from separate runs.

For indexed datasets, see [real data](../../docs/qwen4/35b.md#real-data).
For the 125B-A6B model, use the separate [Qwen3.8-Next-Flash guide](Qwen3.8-next-flash.md).
