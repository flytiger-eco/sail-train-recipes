# Qwen3.8-Flash-Next — Megatron-LM Core CLI Recipes

Training recipes for **Qwen3.8-Flash-Next** (Qwen4-Exp; 125B total / A6B activated
MoE) that run directly through Megatron-LM-for-sail — no `megatron.bridge`, no
ms-swift.

Division of labor: **Megatron-LM-for-sail supplies the functional components**
(the Qwen4-Exp model implementation, `pretrain_hybrid.py`, the QSA/GDN/Engram
kernels and the parity harness, pinned to commit `4e7d388`); **these scripts
assemble the command line** — model shape, parallel layout, backend selection,
optimizer and data layout are decided here.

There are two entry paths: build the dedicated image below (the pinned
checkout is baked in), or run inside an existing cluster image with a manual
checkout:

```bash
git clone https://github.com/flytiger-eco/Megatron-LM-for-sail /workspace/Megatron-LM-for-sail
git -C /workspace/Megatron-LM-for-sail checkout 4e7d388b683fdf85098f3eb85bc190486251f4aa
```

The commit pin is **temporary**: the Qwen4-Exp/QSA support rides on
`feat/qwen38-next-flash` (PR #52) and is not in `sail/dev` yet, so merge is
deliberately deferred. Once it lands in `sail/dev`, move the pin to a `dev`
commit. `internal/ppu_env.sh` gates the checkout on the QSA backend files
themselves, so a wrong checkout fails fast instead of at import time.

## Quickstart: build the image, start the container, run the preset

**1 — build the image** (reuses the Qwen3.5 Dockerfile; the pinned Megatron
checkout is baked in at `/workspace/Megatron-LM-for-sail`, so no separate
clone is needed):

```bash
docker build -f dockers/Dockerfile.Qwen35 \
  --build-arg MEGATRON_REF=4e7d388b683fdf85098f3eb85bc190486251f4aa \
  -t ppu-qwen38:M890 .
```

On GitHub, dispatch the `sail-dockerfile-qwen35.yml` workflow with
`megatron_ref=4e7d388b683fdf85098f3eb85bc190486251f4aa`,
`image_name=qwen38` to build and push the same image to GHCR.

**2 — start the container** (per node, host shell with docker; then exec in):

```bash
docker run -d --name qwen38-run --rm \
    --privileged --network host --ipc host --shm-size=8g \
    -v /path/to/sail-train-recipes:/ws/recipes \
    -v /mnt/nas:/mnt/nas -v /cpfs:/cpfs:ro \
    ppu-qwen38:M890 sleep infinity
docker exec -it qwen38-run bash
```

`--privileged --network host --ipc host --shm-size=8g` mirror the flags of
every validated run (the 8 rank processes share host shm for the
collectives); mount the storage your data/checkpoint paths live on.

**3 — run the preset** (inside the container):

```bash
MEGATRON_LM_PATH=/workspace/Megatron-LM-for-sail \
  bash /ws/recipes/best_practice/qwen4/tune_qwen38_next_flash_proxy_1n8gpu.sh
```

For the full-body 8-node preset, start the same container on every node and
set `NODE_RANK`/`RANK` per node — see Usage below.

## Presets

| Preset | Entry | Shape | Measured |
|---|---|---|---|
| Proxy, one node | `tune_qwen38_next_flash_proxy_1n8gpu.sh` | 16 Megatron layers (8 blocks), 256E @ EP8, MBS1×GA4 = GBS32, seq 8192, bshd4k | **5.57 s/step, 82.8 TFLOP/s/GPU, 98.6 GB** (8×ZW-M890P) |
| Full body, 8 nodes | `tune_qwen38_next_flash_full_64gpu.sh` | 48 layers / 512E, 8 nodes × 8 PPUs, seq 8192, TP2/EP16 | not measured on PPU yet — first run is a validation run |

## QSA backends

Selected with `QSA_BACKEND` (exported as `MCORE_QSA_SPARSE_BACKEND`):

| Backend | What it is | Notes |
|---|---|---|
| `miles_triton` (default) | PPU-tuned miles Triton block-sparse kernel (vendored; base-2 softmax, PPU launch configs) | fastest on PPU; no extra dependency |
| `ppu_fa3` | QSA-enabled `flash_attn_3` wheel (`torch.ops.flash_attn_3::qsa_bwd`) | external wheel, install before use; slower than miles at seq 8192 on PPU |
| `dense` | full attention through TE | 256E/8-GPU/8K **OOMs** (>144 GB); works at 32E/4-GPU |

`--qsa-indexer-loss-impl layout` is always set: the default `fused` impl needs
Blackwell (CuTe DSL) and fails on PPU.

## Usage

Proxy preset (defaults match the measured 256E/8-GPU row):

```bash
MEGATRON_LM_PATH=/workspace/Megatron-LM-for-sail \
  bash tune_qwen38_next_flash_proxy_1n8gpu.sh
```

Full body, eight nodes (same command everywhere, `NODE_RANK`/`RANK` differs):

```bash
NNODES=8 NODE_RANK=0 MASTER_ADDR=<head> MASTER_PORT=29500 \
  MEGATRON_LM_PATH=/workspace/Megatron-LM-for-sail \
  bash tune_qwen38_next_flash_full_64gpu.sh
```

Continue from a converted HF checkpoint by exporting `LOAD=<dist_ckpt_dir>`
(weights only). The checkpoint converter and the conversion contract live in
the Megatron checkout under `examples/qwen4exp/docs/checkpoint/` and
`tools/engram/`.

`EXTRA_ARGS` is appended last (Megatron argparse: last wins), so it overrides
anything — e.g. `EXTRA_ARGS="--optimizer muon"` once `emerging-optimizers` is
in the image; the presets default to Adam.

Both presets default to **benchmark mode** (`BENCH_MODE=1`): `--mock-data` and
`--moe-router-force-load-balancing` hold every step at the steady-state shape
the measured numbers refer to. For real training set `BENCH_MODE=0` — both
flags are omitted entirely and the router trains normally; supply the data
flags (`--data-path` and friends) via `EXTRA_ARGS`.

## Image

The recipe reuses `dockers/Dockerfile.Qwen35` — the Qwen4-Exp/QSA support
rides on the Megatron checkout the image already clones, so the Qwen3.8 build
only overrides MEGATRON_REF (no model patch; the QSA kernels are gated by greps):

```bash
docker build -f dockers/Dockerfile.Qwen35 \
  --build-arg MEGATRON_REF=4e7d388b683fdf85098f3eb85bc190486251f4aa \
  -t ppu-qwen38:M890 .
```

The same switches are exposed as `workflow_dispatch` inputs on the
`sail-dockerfile-qwen35.yml` workflow (`megatron_ref` /
`image_name=qwen38`). The optional QSA
`flash_attn_3` wheel (needed only for `ppu_fa3`) is deliberately not baked
in. The validated stacks:

| Cluster | Image | torch / TE / fla / triton |
|---|---|---|
| eu95 (u256–u259) | `pkg.flytiger-eco.com/docker_release/llm:sdk2.2.1-pytorch2.13.0-…-20261116` | 2.13 / 2.18 / 0.4.1 / 3.7 |
| ICN64 (a1–a8) | `qwen38-exp:pr6315-opt` (machine-local tag; the `Dockerfile.Qwen35` reuse reproduces this torch-2.10 stack) | 2.10 / 2.18 / 0.5.2 / 3.6 |

`internal/ppu_env.sh` sets the PPU kernel switches that were part of every
validated run (`PYTORCH_ENABLE_PPU_*`, `NVTE_USE_CUTLASS_GROUPED_GEMM`,
`NVTE_CUTLASS3_INCLUDE_DIR`); the tune scripts own
`CUDA_DEVICE_MAX_CONNECTIONS` and `PYTORCH_CUDA_ALLOC_CONF`.

## Measured proxy numbers (seq 8192, bshd4k, Adam)

16 layers / 32E / EP4 / 4 PPUs:

| QSA backend | Step | TFLOP/s/GPU | reserved |
|---|---|---|---|
| dense (TE full attention) | 7.59 s | 60.7 | 96.6 GB |
| miles, base-e tuned launch configs | 6.47 s | 71.3 | 87.5 GB |

16 layers / 256E / EP8 / 8 PPUs (preset default shape):

| QSA backend | Step | TFLOP/s/GPU | reserved |
|---|---|---|---|
| miles, base-e tuned launch configs | 5.58 s | 82.6 | 98.6 GB |
| miles tuned2 (preset default) | 5.57 s | 82.8 | 98.6 GB |

Steady state excludes iteration 1 (kernel compilation). For reference, the
previous Megatron-Bridge path measured 51.9 TFLOP/s/GPU on a 4-block/512E
single-node shape; the same-load difference is dominated by the QSA backend
(dense/flex → tuned sparse miles, −2.82 s/step) and the PLE host-offload →
Engram on-device switch (−0.24 s/step).

## Files

```
best_practice/qwen4/
├── internal/ppu_env.sh                          # PPU kernel switches, checkout check, QSA backend args
├── tune_qwen38_next_flash_proxy_1n8gpu.sh       # proxy preset, 1 node x 8 PPUs (full argv, self-contained)
├── tune_qwen38_next_flash_full_64gpu.sh         # 48L/512E preset, 8 nodes x 8 PPUs (full argv, self-contained)
└── Qwen3.8-next-flash.md
```

## Known limits

* The full 48L preset has not been measured on PPU; its TP2/EP16 layout is the
  first thing to check on the validation run (activations are ~130 GiB at any
  EP; the upstream EP64/DP1 shape does not fit on 144 GB cards).
* `ppu_fa3` needs the QSA `flash_attn_3` wheel installed in the image
  (`flash_attn_3-3.0.0b1+qsa…whl`, with `torch.ops.flash_attn_3::qsa_bwd`).
* Muon (`--optimizer muon`) needs `emerging-optimizers`; the presets default to
  Adam.
* Only the bshd4k data layout is supported on PPU; the upstream thd32k layout
  needs the GB300-only MoK and cuDNN QSA kernels.
