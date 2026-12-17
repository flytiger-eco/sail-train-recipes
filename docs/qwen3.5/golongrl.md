# GoLongRL on M890

[Back to Qwen3.5](../../best_practice/qwen3.5/README.md)

## GoLongRL Long-Context GRPO (slime 0.4.0 RL)

Long-context GRPO reinforcement-learning recipe for **Qwen3.5-35B-A3B** (hybrid Gated-Delta-Net + full-attention MoE) on a single node of **8x M890** (144 GiB per card), using **slime 0.4.0** (Megatron-LM training backend + SGLang rollout, colocated on the same cards, orchestrated by Ray).

This recipe covers the GoLongRL long-context band sweep (32k / 64k / 128k / 256k prompt context) and the PPU adaptation needed to run it: native GDN chunkwise context-parallel, the GDN weight-conversion gamma fix, TE fused cross-entropy, the contiguous data-plane single all-to-all, the GoLongRL reward plugin, the colocate `expandable_segments` IPC fix, and a hybrid-aware forward-FLOPs model.

### Experiment Setup / Baseline

| Item | Value |
|------|-------|
| Hardware | 8x M890, 144 GiB/card, single node |
| Base image | `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.1-2.11.0-ubuntu24.04-cuda13.0-slime0.4.0-py312-20261111` |
| Framework | slime 0.4.0 (editable `/root/slime`), Megatron-LM (editable `/root/Megatron-LM`), sglang-for-sail (editable) |
| Model | Qwen3.5-35B-A3B — 40 layers (30 GDN linear-attn + 10 full-attn, `full_attention_interval=4`), hidden 2048, 256 experts top-8 |
| Dataset | [Kwai-Klear/GoLongRL](https://huggingface.co/datasets/Kwai-Klear/GoLongRL), banded by prompt token length |
| Precision | bf16 params, fp32 grad all-reduce + fp32 attention softmax, precision-aware optimizer |
| Workload | GRPO, `n_samples_per_prompt=8`, rollout batch 16, global batch 128, KL/entropy coef 0 |
| Metric | warm-step (step1/step2) actor train wall time, tokens/s, peak reserved memory; step0 excluded (cold JIT) |

Noise floor for matched-step comparisons is ±2%; conclusions use the mean of the
two warm steps. Memory is reported in GiB (`torch.cuda.max_memory_* / 1024**3`).

### Quick Start

#### 1. Build the image (from repository root)

```bash
docker build -f dockers/Dockerfile.Qwen35SlimeGoLongRL -t ppu-qwen35-golongrl:M890 .
# If your host needs a proxy for the math_verify pip install:
#   docker build --build-arg GIT_PROXY=http://<proxy>:<port> -f dockers/Dockerfile.Qwen35SlimeGoLongRL -t ppu-qwen35-golongrl:M890 .
```

The Dockerfile applies two combined patches — `qwen35-golongrl-megatron.patch` to
the Megatron-LM tree and `qwen35-golongrl-slime.patch` to the slime tree (the latter
includes the GoLongRL reward plugin under `slime_plugins/rm/` as new files) — then
installs `math_verify==0.9.0` and runs static landing checks (patch-effect anchors +
`py_compile`). The two patches were consolidated from the original per-feature set
and verified byte-identical to its sequential apply on the pristine base image.

#### 2. Create the container from the repository root (host)

```bash
docker run -dit --name golongrl_m890 \
    --network=host --ipc=host --pid=host --privileged --init \
    --shm-size=64g --ulimit memlock=-1 --ulimit stack=67108864 \
    --device=/dev/infiniband --device=/dev/alixpu_ctl --device=/dev/alixpu \
    -v "$PWD:/workspace/sail-train-recipes:ro" \
    -v /mnt:/mnt -v /cpfs:/cpfs \
    ppu-qwen35-golongrl:M890 /bin/bash
```

#### 3. Prepare weights and data (inside container)

Set the storage roots to your layout first (config block at the top of each
script); the defaults are neutral placeholders.

```bash
cd /workspace/sail-train-recipes/best_practice/qwen3.5/rl/slime
export MODEL_ROOT=/path/to/models NAS_ROOT=/path/to/golongrl
export HF_CKPT=${MODEL_ROOT}/Qwen3.5-35B-A3B

# TP2 weights for the 64k/128k bands:
bash prepare_weights.sh
# TP1 weights for the 32k/256k bands (conversion TP must match training TP):
CONVERT_TP=1 SAVE_DIR=${MODEL_ROOT}/Qwen3.5-35B-A3B_slime_torch_dist_gdn_tp1 bash prepare_weights.sh

# Band jsonl (HF download -> token counting -> banding -> slime jsonl):
bash prepare_data.sh                 # all four bands; BAND=32k for a single band
```

#### 4. Train / tune (inside container)

`GDN_TORCH_DIST` auto-resolves to the `_tp${TP}` directory matching each band's training TP (32k/256k → TP1, 64k/128k → TP2); set it explicitly to override.

```bash
# 32k recommended config (TP1 CP4 EP8, DP2, no recompute):
BAND=32k bash train.sh

# 128k recommended config (TP2 CP4 EP8, block-recompute 20 layers, expandable on):
BAND=128k bash train.sh

# 256k (TP1 CP8 EP8, full-uniform recompute, expandable on; auto-resolves TP1 weights):
BAND=256k bash train.sh
```

### Performance Results

Validated on 8x M890, bf16, GRPO `n=8`, rollout batch 16 / global batch 128.
All times are the mean of warm steps 1-2 (step0 cold-JIT excluded), read from slime's
`perf/*` metrics. The four time columns are nested calibers, not alternatives:
- **Rollout** = `rollout_time` — SGLang generation.
- **Actor train** = `actor_train_time` — Megatron fwd/bwd/optimizer only.
- **Train phase** = `train_time` — actor train + ref_log_probs + data_preprocess.
- **Full step** = `step_time` — end-to-end (rollout + train phase + weight sync + sleep/wake).

`Train tok/s` = `actor_train_tok_per_s` (training tokens/s, pairs with Actor train).
`Reserved` is the peak train-phase reserved memory per card (144 GiB capacity).

| Band | Parallelism | Recompute | Rollout (s) | Actor train (s) | Train phase (s) | Full step (s) | Train tok/s | Reserved (GiB) |
|------|-------------|-----------|------------:|----------------:|----------------:|--------------:|------------:|---------------:|
| 32k  | TP1 CP4 EP8 (DP2) | off          | 162.8 | 148.7  | 200.1  | 398.9  | 24938 | 124.0 |
| 64k  | TP2 CP4 EP8 (DP1) | off          | 244.2 | 381.0  | 507.5  | 772.7  | 20962 | 126.1 |
| 128k | TP2 CP4 EP8 (DP1) | block (20)   | 586.4 | 940.7  | 1205.1 | 1806.8 | 15986 | 129.5 |
| 256k | TP1 CP8 EP8 (DP1) | full-uniform | 945.4 | 2890.3 | 3581.6 | 4543.5 | 10210 | 136.1 |

Reproduce a row (inside container, after weights/data prep):

```bash
# 32k
BAND=32k NUM_ROLLOUT=3 EXP_TAG=perf32k bash train.sh
# 128k
BAND=128k NUM_ROLLOUT=3 EXP_TAG=perf128k bash train.sh
```

### Files

| File | Description |
|------|-------------|
| `train.sh` | Training/tuning entry with per-band validated defaults. |
| `prepare_weights.sh` | HF -> GDN torch_dist weight conversion. |
| `prepare_data.sh` | GoLongRL HF -> banded slime jsonl (idempotent). |
| `../../dockers/Dockerfile.Qwen35SlimeGoLongRL` | Image build (base + adaptation patches + reward). |
| `../../dockers/patches/qwen35-golongrl-megatron.patch` | Megatron-LM adaptation (GDN CP + contiguous a2a). |
| `../../dockers/patches/qwen35-golongrl-slime.patch` | slime adaptation (GDN/TE-CE/IPC/FLOPs + reward plugin). |

### Environment Variables

| Variable | Meaning |
|----------|---------|
| `BAND` | Context band `32k` / `64k` / `128k` / `256k`; selects per-band parallelism + recompute defaults. |
| `MODEL_ROOT` / `NAS_ROOT` | Storage roots (override to your layout). |
| `HF_CKPT` / `GDN_TORCH_DIST` | HF snapshot / converted GDN weights (use `_tp1` for TP1 bands). |
| `RECOMPUTE` / `RECOMPUTE_NUM_LAYERS` | Recompute mode (`off`/`on`/`selective`/`block`) and block layer count. |
| `TP_OVERRIDE` / `CP_OVERRIDE` / `MTPG_OVERRIDE` / `RECOMPUTE_OVERRIDE` | Override per-band parallelism / max-tokens-per-gpu / recompute. |
| `NUM_ROLLOUT` / `SAVE_INTERVAL` / `EXP_TAG` | Rollouts / save cadence / ckpt-dir tag. |
| `OFFLOAD` | Optimizer CPU offload + D2H/H2D overlap (`on` by default). |
| `DP_ATTN` / `RADIX` | SGLang DP attention / radix prefix cache. |
| `GCS_PORT` / `DASH_PORT` | Ray ports (avoid the 10002-19999 worker range). |
| `EXTRA_TRAIN_ENV_JSON` | JSON object of extra Ray runtime `env_vars` (ablation knob). |

The script also defaults `PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1` (32k ablation: -3.0% train time), per-band `SLIME_ENABLE_EXPANDABLE_SEGMENTS` (requires the IPC patch), `SLIME_USE_TE_CROSS_ENTROPY=0`, and `MOE_GROUPED_GEMM=0`; override via the environment or `EXTRA_TRAIN_ENV_JSON`.

---

## GoLongRL Long-Context RL with verl 0.9.1 (8x M890)

Single-node (8x ZW-M890P, 144GiB/card) GRPO recipe for Qwen3.5-35B-A3B on the GoLongRL long-context bands (32k/64k/128k/256k), built on verl 0.9.1 (Megatron actor + colocate sglang rollout). The GDN context-parallel path is switched from headwise to **chunkwise CP** (ported from the validated slime m890 adaptation): the outer data plane stays **zigzag** (Megatron-Bridge packs embeddings with align=tp*cp*2), and chunkwise GDN layers convert zigzag->contiguous internally via fla `cp_context`. Chunkwise removes the headwise `linear_num_value_heads % (tp*cp) == 0` constraint, unlocking TP1 combinations (TP1 auto-disables sequence parallel, +~40GB activations). verl loads HF weights directly through Megatron-Bridge — no offline torch_dist conversion; `main_ppo` starts its own ray head.

### Experiment Setup

| Item | Value |
|------|-------|
| Hardware | 8x ZW-M890P (144GiB/card), single node |
| Base image | `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.1-2.11.0-ubuntu24.04-cuda13.0-sglang-verl0.9.1-py312-20261113` |
| Frameworks | verl 0.9.1 (editable `/opt/verl`), megatron-core 0.18.0+ba7b5ebce, megatron-bridge 0.5.2, TE 2.16+v0.1.0.ppu2.2.0, sglang 0.5.12+v0.2.0.ppu2.2.0, fla 0.5.2, torch 2.11.0 PPU |
| TMS | zhuzilin `torch_memory_saver` 0.0.9.post1+slime @bdab8c5 (cu13 .so; VMM preload hooks coexist with `expandable_segments`) |
| Model | Qwen3.5-35B-A3B (HF; Megatron-Bridge provider, `vanilla_mbridge=False`) |
| Data | [Kwai-Klear/GoLongRL](https://huggingface.co/datasets/Kwai-Klear/GoLongRL), banded parquets `golongrl-verl-bands/band{32k,64k,128k,256k}/{train,val}.parquet` |
| Precision | bf16 train / rollout; GRPO, lr 1e-6, batch 16 x n8, mini-batch 16 |

Band configs (validated defaults; rollout always TP8-EP8; `expandable_segments:True` on for all bands):

| Band | Prompt/Resp | TP | CP | EP | DP | Recompute | Offload frac | Engine util |
|------|-------------|----|----|----|----|-----------|--------------|-------------|
| 32k  | 28600/4096  | 1 | 4 | 8 | 2 | off | 1.0 | 0.7 |
| 64k  | 61380/4096  | 2 | 4 | 8 | 1 | off | 1.0 | 0.7 |
| 128k | 122800/8192 | 2 | 4 | 8 | 1 | block(20) | 1.0 | 0.7 |
| 256k | 253900/8192 | 1 | 8 | 8 | 1 | full-uniform | 0.8 | 0.55 |

### Quick Start

```bash
# 1. Build the image (from repository root; CPU/network job, no GPU needed)
docker build -f dockers/Dockerfile.Qwen35VerlGoLongRL -t ppu-qwen35-golongrl-verl:M890 .

# 2. Start the container from the repository root. Avoid ray stop on shared hosts.
docker run -d --name golongrl_verl --privileged --shm-size=64g \
    --network=host --ipc=host --init --pid=host \
    --device /dev/infiniband --device /dev/alixpu_ctl --device /dev/alixpu \
    -v /mnt:/mnt -v /path/to/workspace:/workspace \
    -v "$PWD:/workspace/sail-train-recipes:ro" \
    ppu-qwen35-golongrl-verl:M890 sleep infinity

# 3. Prepare weights (HF download + integrity check; no TP conversion) and
#    data (B1 full tokenize ~1-2h; idempotent, resumable)
docker exec golongrl_verl bash /workspace/sail-train-recipes/best_practice/qwen3.5/rl/verl/prepare_weights.sh
docker exec golongrl_verl bash -c 'DATA_DIR=/workspace/golongrl/datas bash /workspace/sail-train-recipes/best_practice/qwen3.5/rl/verl/prepare_data.sh'

# 4. Train (preflight refuses unless all 8 cards are idle)
docker exec golongrl_verl bash -c 'BAND=32k NAS_ROOT=/workspace/golongrl bash /workspace/sail-train-recipes/best_practice/qwen3.5/rl/verl/train.sh'
# Other bands / probes:
#   BAND=256k bash train.sh
#   BAND=32k TP_OVERRIDE=2 CP_OVERRIDE=4 EXP_TAG=dp1 bash train.sh
#   BAND=128k RECOMPUTE_OVERRIDE=off bash train.sh   # memory-boundary probe
```

### Performance Results

Validated on 8x M890, bf16, GRPO `n=8`, rollout batch 16 / global batch 128. All times are the mean of warm steps 2-5 (step 1 cold-JIT excluded), read from verl's `timing_s/*` metrics. The three time columns are nested calibers, not alternatives:
- **Rollout** = `timing_s/gen` — sglang generation.
- **Actor train** = `timing_s/update_actor` — Megatron fwd/bwd/optimizer only.
- **Full step** = `timing_s/step` — end-to-end (rollout + old_log_prob + ref + actor train + weight sync).

`Step tok/s` = `perf/throughput` (end-to-end tokens/s, pairs with Full step). `Reserved` is the peak actor reserved memory per card (`actor/perf/max_memory_reserved_gb`, GiB = `max_memory_reserved / 1024**3`; 144 GiB capacity). rollout↔actor logprob pearson ≥ 0.9985 across all runs confirms the chunkwise CP forward matches the sglang rollout numerically.

| Band | Parallelism | Recompute | Rollout (s) | Actor train (s) | Full step (s) | Step tok/s | Reserved (GiB) |
|------|-------------|-----------|------------:|----------------:|--------------:|-----------:|--------------:|
| 32k  | TP1 CP4 EP8 (DP2) | off          | 122.4 | 171.4  | 420.5  | 1102 | 113.7 |
| 64k  | TP2 CP4 EP8 (DP1) | off          | 216.9 | 440.9  | 964.6  | 1038 | 109.6 |
| 128k | TP2 CP4 EP8 (DP1) | block (20)   | 533.8 | 1041.4 | 2199.5 | 856  | 135.0 |
| 256k | TP1 CP8 EP8 (DP1) | full-uniform | 1188.6 | 3165.0 | 5922.9 | 642  | 135.1 |

Reproduce a row (inside the container, after weights/data prep):

```bash
cd /workspace/sail-train-recipes/best_practice/qwen3.5/rl/verl
# 32k
BAND=32k EXP_TAG=perf32k NAS_ROOT=/workspace/golongrl bash train.sh
# 128k
BAND=128k EXP_TAG=perf128k NAS_ROOT=/workspace/golongrl bash train.sh
```

### Files

| File | Description |
|------|-------------|
| `train.sh` | Training/tuning entry with per-band validated defaults, preflight, and `TUNE_STATUS: OK/FAILED` marker. |
| `prepare_weights.sh` | HF weight presence check / download fallback / architecture integrity validation. |
| `prepare_data.sh` | GoLongRL download -> token count -> band windows -> verl 5-column parquets (idempotent). |
| `../../dockers/Dockerfile.Qwen35VerlGoLongRL` | Image build (official verl 0.9.1 base + TMS + adaptation patches + final guard). |
| `../../dockers/patches/qwen35-golongrl-verl.patch` | Combined verl-tree patch (12 files: rollout stability, GoLongRL reward, TE CE memory opt, zigzag CP wiring). |
| `../../dockers/patches/qwen35-golongrl-verl-megatron.patch` | Combined site-packages patch (12 files: megatron TMS hookmode + chunkwise GDN CP + a2a converter, sglang KV resume serialize). |

### Environment Variables

| Variable | Meaning |
|----------|---------|
| `BAND` | Context band `32k` / `64k` / `128k` / `256k`; selects per-band validated defaults. |
| `NAS_ROOT` | Root for models/datas/logs (`/workspace/golongrl` by default). |
| `TP_OVERRIDE` / `CP_OVERRIDE` / `EP_OVERRIDE` | Actor parallelism overrides for probes (TP*CP must divide 8, EP<=8). |
| `RECOMPUTE_OVERRIDE` | Recompute override: `off` / `on` / `block` / `selective`. |
| `TOTAL_STEPS` | Training steps for the smoke/tuning run (`5` by default). |
| `EXP_TAG` | Experiment tag in log/experiment names. |

See the script header for the remaining knobs (offload fraction, engine memory util, CP mode, extra hydra overrides).
