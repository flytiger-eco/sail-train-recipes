# Qwen3.5-VL Best Practices

Training and MFU tuning recipes for **Qwen3.5-VL** on **PPU M890**.

## Experiment Setup

Qwen3.5 natively supports multimodal input through a ViT: images are encoded into vision tokens and merged with the text tokens before entering the LLM. Two workload types are used for performance analysis:

1. Image-heavy: fill the sequence with as many 1920x1080 images as needed to reach the target sequence length, padded with a small amount of text.
2. Text-only: pad pure text to the target sequence length.

All images and text are randomly generated for performance analysis.

| Item | Configuration |
|------|---------------|
| Hardware | PPU M890 (144G), ICN interconnect, 8 GPUs per node |
| Software | SAIL DOCKER 2v2: `pkg.flytiger-eco.com/docker_release/sdk2.2.0-cuda13.0-ubuntu24-py312-20261001` |
| Code | [sail-train-recipes](https://github.com/flytiger-eco/sail-train-recipes) |
| Precision | bf16 |
| Metric | Avg TFLOP/s/GPU over post-warmup iterations. Rows refreshed on 2026-11-03 use the median of iterations 12–20 (warmup and profiler steps excluded). |

### Optimization defaults

The `tune_*.sh` scripts apply the full dense optimization set from the M890 image, including the chunkwise CP dispatch and the fused pre-GDN kernel, by default. The commands below therefore only set the sweep axis (sequence length, image count) and, where a row differs from the script default, the component layout:

| Optimization | Enabled by | Applies to |
|--------------|------------|------------|
| FLA 0.5.2 + chunkwise-CP backport (PR#18/19) | image | 2B / 4B / 9B / 27B |
| causal-conv1d 1.7.0 (sm89) | image | 2B / 4B / 9B / 27B |
| Fused pre-GDN kernel (`--gdn-fused-pre-gdr`) | script default | 2B / 4B / 9B / 27B |
| Chunkwise CP (`--linear-cp-mode chunkwise`) | script default (inert at CP=1) | 2B / 4B / 9B / 27B; 122B-A10B only at CP=1 — at CP>1 the script uses headwise because chunkwise deadlocks on that model |
| SwiGLU CUDA-C (`MEGATRON_SWIGLU_USE_CUDAC=1`) | script default | 2B / 4B / 9B / 27B / 122B-A10B |
| FLA kernel cache (`FLA_CACHE_MODE=default`) | script default | 2B / 4B / 9B / 27B / 122B-A10B |
| PCCL comm knobs (`PCCL_CTA_POLICY`, `PCCL_GRAPH_REGISTER=0`) | script default | 2B / 4B / 9B / 27B / 122B-A10B |
| PPU elementwise/broadcast opt, expandable segments | script default | all models |

MoE-only optimizations (deep_ep dispatcher, `MEGATRON_MOE_TOPK_RECONSTRUCT`, TE RTC grouped GEMM) do not apply to these dense models. `tune_35b_a3b.sh` adds the MIMO EP-overlap schedule (`ENABLE_EP_OVERLAP=1`) on the pure-text rows that qualify; the other scripts leave it unset.

## M890 Quick Start

Build and run the M890 image from the repository root:

```bash
docker build -f dockers/Dockerfile.Qwen35 -t ppu-qwen35:M890 .
docker run --privileged --ipc=host --pid=host --network=host -v /etc/environment:/etc/environment  --ulimit memlock=-1 --shm-size=10.24gb \
  --ulimit stack=67108864 --init -dt --cap-add=IPC_LOCK \
  -v $(pwd):/workspace/sail-train-recipes \
  --name=qwen35_sail_train \
  ppu-qwen35:M890 /bin/bash
```

## Performance Results

Image resolution: 1920x1080 unless stated otherwise.

### Dense Models

**2B model** (1 node, 8 GPUs):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 4096 | 0 | 1 | 8 | 196.0 |
| TP=1 DP=8 | 4096 | 2 | 1 | 8 | 147.3 |
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 216.3 |
| TP=1 DP=8 | 8192 | 4 | 1 | 8 | 154.4 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-2B"

SEQ_LEN=4096 NUM_IMAGES=0 bash tune_2b.sh

SEQ_LEN=4096 NUM_IMAGES=2 bash tune_2b.sh

SEQ_LEN=8192 NUM_IMAGES=0 bash tune_2b.sh

SEQ_LEN=8192 NUM_IMAGES=4 bash tune_2b.sh
```

**4B model** (1 node, 8 GPUs):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 4096 | 0 | 1 | 8 | 204.0 |
| TP=1 DP=8 | 4096 | 2 | 1 | 8 | 164.4 |
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 219.3 |
| TP=1 DP=8 | 8192 | 4 | 1 | 8 | 173.2 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-4B"

SEQ_LEN=4096 NUM_IMAGES=0 bash tune_4b.sh

SEQ_LEN=4096 NUM_IMAGES=2 bash tune_4b.sh

SEQ_LEN=8192 NUM_IMAGES=0 bash tune_4b.sh

SEQ_LEN=8192 NUM_IMAGES=4 bash tune_4b.sh
```

**9B model** (1 node, 8 GPUs):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 4096 | 0 | 1 | 8 | 249.3 |
| TP=1 DP=8 | 4096 | 2 | 1 | 8 | 182.4 |
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 262.1 |
| TP=2 DP=4 | 8192 | 4 | 1 | 8 | 180.1 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-9B"

SEQ_LEN=4096 NUM_IMAGES=0 bash tune_9b.sh

SEQ_LEN=4096 NUM_IMAGES=2 bash tune_9b.sh

SEQ_LEN=8192 NUM_IMAGES=0 bash tune_9b.sh

SEQ_LEN=8192 NUM_IMAGES=4 BEST_LANG="language=tp=2,cp=1,ep=1,dp=4,etp=1,pp=1,rank_offset=0" bash tune_9b.sh
```

**27B model** (2 nodes, 16 GPUs, +FSDP):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=2 DP=8 +FSDP | 4096 | 0 | 1 | 8 | 210.2 |
| TP=2 DP=8 +FSDP | 4096 | 2 | 1 | 8 | 181.7 |
| TP=2 DP=8 +FSDP | 8192 | 0 | 1 | 8 | **224.7** |
| TP=2 DP=8 +FSDP | 8192 | 4 | 1 | 8 | 193.1 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-27B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=0 bash tune_27b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=2 bash tune_27b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=0 bash tune_27b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=4 bash tune_27b.sh
```

### MoE Models

**35B-A3B model** (2 nodes, 16 GPUs, MIMO):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 EP=16 DP=16 | 4096 | 0 | 1 | 8 | 117.9‡ |
| TP=1 EP=16 DP=16 | 4096 | 2 | 1 | 8 | 112.3 |
| TP=1 EP=16 DP=16 | 8192 | 0 | 1 | 8 | 133.2‡ |
| TP=1 EP=16 DP=16 | 8192 | 4 | 1 | 8 | 100.1 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-35B-A3B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=0 ENABLE_EP_OVERLAP=1 bash tune_35b_a3b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=2 bash tune_35b_a3b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=0 ENABLE_EP_OVERLAP=1 bash tune_35b_a3b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=4 BEST_LANG="language=tp=2,cp=1,ep=16,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=2,cp=1,dp=8,rank_offset=0" bash tune_35b_a3b.sh
```

`‡` = measured with EP overlap (`ENABLE_EP_OVERLAP=1`). Overlap requires pure text, language TP=CP=PP=1 and the DeepEP dispatcher without shared-expert overlap, so the image-heavy rows leave it off.

#### MegaMoE (fused MoE megakernel)

`ENABLE_MEGAMOE=1` (default `0`, so every row above is unchanged) replaces MoE dispatch, expert compute and combine with TransformerEngine's BF16 MegaMoE kernel through MCore's `moe_megakernel_backend="te_ppu_rtc"`. `MEGAMOE_BACKEND` defaults to `te_ppu_rtc`. The entrypoint writes `moe_megakernel_backend` and `moe_megakernel_backend_config={"shared_expert_mode": "native"}` onto the language `TransformerConfig`; every other switch (DeepEP flex + autotune + ICN peers, CUDA graph scopes, `--cross-entropy-fusion-impl te`, `--linear-cp-mode chunkwise --gdn-fused-pre-gdr`, recompute, force load balancing) is passed exactly as before.

Constraints enforced by MCore and mirrored by the entrypoint — the run refuses (or, for the switches below, logs and drops) instead of silently training a different model:

- BF16 only (no fp8/fp4/fp8-param/fp4-param), bias-free SwiGLU experts, `moe_grouped_gemm=True`, `moe_single_grouped_weight=False`, `transformer_impl=transformer_engine`.
- Language TP=1 and ETP=1 (the baseline `TP=1 EP=16 ETP=1` layout qualifies; the 8192/4-img row at `TP=2` does not).
- Not supported by `te_ppu_rtc` and dropped with a warning: `ENABLE_EP_OVERLAP`/`DELAY_WGRAD`, `--moe-shared-expert-overlap`, `--enable-fp8`, `--moe-expert-rank-capacity-factor`, `--enable-full-offload`, `--enable-fine-grained-offload`. Set `MEGAMOE_CONFLICT_OK=<switch,...>` to turn a drop into a hard error instead (useful in CI to pin the intent).
- A `--cuda-graph-scope` that contains `moe`, `moe_postprocess`, `full` or `all` is rejected; the default `attn,moe_router,moe_preprocess` scope is fine.
- `shared_expert_mode` must not be `fused`, and the dict must not carry kernel tuning options.

`ENABLE_MEGAMOE=1` needs an MCore with `megatron/core/transformer/moe/megakernel/` and the `moe_megakernel_backend` field (flytiger-eco/Megatron-LM-for-sail `main`) plus TE with `transformer_engine.pytorch.mega_moe.bf16_mega_moe`; against the older MCore in the current image the entrypoint aborts at startup with that message.

When comparing a MegaMoE run against the table above, use the same measurement rule: drop the CUDA-graph warmup iterations (and any profiler step) and take the median of the tail iterations — on the default `TRAIN_ITERS=20` / `CUDA_GRAPH_WARMUP_STEPS=5` that is the median of iterations 12–20. A mean over all 20 iterations, or a window that still contains the first iteration's RTC/autotune compiles, is not comparable and will understate or overstate the kernel change.

> Multi-node runs: launch the same command on each node with the correct `RANK` and the same `MASTER_ADDR`/`MASTER_PORT`.
> All tuning scripts share the same environment variables. Override them as needed.
> Logs are written to `$OUTPUT_DIR/<tag>/train_node${RANK}.log`, with the tensorboard directory next to it; each run also writes `meta/run.env` (resolved profile mode, window and launch parameters), `meta/cmd.txt` (the exact command) and `meta/model_structure.json` (module tree and parameter inventory) under the same tag directory.
> Profiling is one switch: `PROFILE=torch` writes a torch profiler trace and `<tag>/profile/memory_snapshot_node${RANK}.pickle`, while `PROFILE=asys` runs the entrypoint through `capture_report.sh` and saves a model_prof report in `<tag>/profile/` instead. Both tools capture the same window: the CUDA-graph warmup iterations, which run eagerly, so the trace keeps real kernel launches and stays clear of graph capture and replay. `PROFILE_STEPS=<start>-<end>` is 1-based and inclusive over training iterations and defaults to the last eager iteration (`5-5` with the default `CUDA_GRAPH_WARMUP_STEPS=5`): iteration 1 is skipped because it pays the dynamo/inductor compiles plus the runtime compiles (TE RTC grouped GEMM, DeepEP autotune, Triton), whose leftovers can trail into the next iterations, and the graph is captured on the iteration after the last warmup one. The Bridge profiler is fed `--profile-step-start <start>-1`, so a one-iteration window still records one step. Python callstacks are on by default (`PROFILER_CALLSTACK=0` turns them off): the `python_function` events make the trace much larger but are what ties a kernel back to the module that launched it. Profiling is off by default because it perturbs the captured steps; a capture run is kept for inspection, not as a performance measurement. The legacy `ENABLE_PROFILER=1` / `CAPTURE_ASYS=1` still map to `torch` / `asys`, but `PROFILE` wins if both are given. After a `PROFILE=torch` run, rank 0 also writes `torch_profile/kernel_summary.txt`: `tools/prof_kernel_summary.py` streams the trace without loading it into memory and reports launches and time for the RTC grouped GEMM family versus the per-expert cuBLAS fallback, plus the top kernels. A fallback in that file means the CUTLASS/RTC arm was not taken (usually a missing include dir or `NVTE_GG_ALLOW_FP32_ACCUM`), so check it before trusting a grouped-GEMM change.

## Long-Sequence Extension (Context Parallel)

Context Parallel (CP) splits the sequence across GPUs, extending the total sequence length while keeping the per-GPU sequence length fixed. The related optimizations ship as patches applied to the Megatron-LM submodule (`3rdparty/Megatron-LM`) by `dockers/Dockerfile.Qwen35`.

**`dockers/patches/qwen35-gdn-chunkwise-cp.patch`** (Megatron-LM side: GDN context-parallel backport + head-pack optimization):

- `ssm/gated_delta_net/gdn.py` (L131): `linear_cp_mode` dispatch — two CP modes are available: chunkwise (sequence sharding + CP-aware linear kernels, no head all-to-all; **recommended, and used by the CP rows refreshed on 2026-11-03**) and headwise (Ulysses-style head all-to-all). At CP=1 the mode has no effect. Exception: 122B-A10B at CP>1 must use headwise — chunkwise deadlocks at the first GDN layer (py-spy: ranks split between `build_cp_context` and MoE allgather, CP all-to-all watchdog on a 8192x3072 qkvzba transfer), so `tune_122b_fsdp.sh` passes `legacy` (mapped to headwise in the VLM entrypoint) for CP>1.
- `ssm/gdn_head_pack.py` (L211): vectorized head-pack CUDA kernel — used by the headwise path only. It packs head segments with 16-byte vectorized memory access before the headwise all-to-all, replacing the `index_select` gather with a single unsegmented a2a.
- `ssm/gated_delta_net/common.py` (L698): falls back to the generic head-perm path when a segment is not 16-byte aligned (e.g. the gate segment of 9B CP8), keeping every configuration usable.

**`dockers/patches/qwen35-gdn-fused-pre-gdr.patch`** (fused pre-GDR kernel, passed by every `tune_*.sh` via `--gdn-fused-pre-gdr`):

- `fusions/fused_pre_gated_delta_rule.py` (L2571): fuses causal_conv1d + SiLU after the GDN projection, QK l2-norm, and g/beta computation into a small number of triton kernels; the gate output is returned as a strided view without materialization, reducing elementwise kernels and intermediate copies.

> Note: the `ssm/gdn_head_pack.py` optimization has a large impact on compute efficiency **when the headwise mode is used**. The M890 has relatively few CUDA cores, so native kernels of this kind are at a disadvantage; the vectorized memory access mitigates the problem. However, when the linear head count per rank after CP sharding no longer satisfies the vectorization requirements, the code falls back to the original implementation and efficiency degrades.

> **How the CP rows below are launched.** Every `tune_*.sh` passes `--linear-cp-mode chunkwise` (except `tune_122b_fsdp.sh` at CP>1, which passes `legacy`/headwise) and `--gdn-fused-pre-gdr` itself, so the commands only vary the sequence length, the component layout and — for CP>1 — `ENABLE_CUDA_GRAPH=0`:
>
> - `--linear-cp-mode chunkwise` is the Mcore default and is inert at CP=1, so the CP=1 row in each grid reproduces the base measurement.
> - The chunkwise CP path runs with CUDA Graph off: the 2B/4B/9B commands set `ENABLE_CUDA_GRAPH=0` for CP>1, and `tune_27b.sh` uses the 27B VLM entrypoint, which has no CUDA Graph. `tune_35b_a3b.sh` sets the same variable on its CP>1 rows.

**2B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 16384 | 0 | 1 | 8 | 219.6 |
| TP=1 CP=2 DP=4 | 32768 | 0 | 1 | 8 | 189.4† |
| TP=1 CP=4 DP=2 | 65536 | 0 | 1 | 8 | **169.1†** |
| TP=1 CP=8 DP=1 | 131072 | 0 | 1 | 8 | **163.0†** |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-2B"

SEQ_LEN=16384 NUM_IMAGES=0 bash tune_2b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=32768 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=2,ep=1,dp=4,etp=1,pp=1,rank_offset=0" bash tune_2b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=65536 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=4,ep=1,dp=2,etp=1,pp=1,rank_offset=0" bash tune_2b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=131072 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=8,ep=1,dp=1,etp=1,pp=1,rank_offset=0" bash tune_2b.sh
```

**4B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 219.3 |
| TP=1 CP=2 DP=4 | 16384 | 0 | 1 | 8 | 194.9† |
| TP=1 CP=4 DP=2 | 32768 | 0 | 1 | 8 | 178.2† |
| TP=1 CP=8 DP=1 | 65536 | 0 | 1 | 8 | **169.6†** |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-4B"

SEQ_LEN=8192 NUM_IMAGES=0 bash tune_4b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=16384 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=2,ep=1,dp=4,etp=1,pp=1,rank_offset=0" bash tune_4b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=32768 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=4,ep=1,dp=2,etp=1,pp=1,rank_offset=0" bash tune_4b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=65536 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=8,ep=1,dp=1,etp=1,pp=1,rank_offset=0" bash tune_4b.sh
```

**9B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 262.1 |
| TP=1 CP=2 DP=4 | 16384 | 0 | 1 | 8 | 238.5† |
| TP=1 CP=4 DP=2 | 32768 | 0 | 1 | 8 | 218.6† |
| TP=1 CP=8 DP=1 | 65536 | 0 | 1 | 8 | **205.2†** |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-9B"

SEQ_LEN=8192 NUM_IMAGES=0 bash tune_9b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=16384 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=2,ep=1,dp=4,etp=1,pp=1,rank_offset=0" bash tune_9b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=32768 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=4,ep=1,dp=2,etp=1,pp=1,rank_offset=0" bash tune_9b.sh

ENABLE_CUDA_GRAPH=0 SEQ_LEN=65536 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=8,ep=1,dp=1,etp=1,pp=1,rank_offset=0" bash tune_9b.sh
```

**27B model (TP=2, 8k base)**

CP extends the total sequence while keeping 8192 tokens per GPU per micro-batch:

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=2 CP=1 DP=8 | 8192 | 0 | 1 | 8 | **224.7** |
| TP=2 CP=2 DP=4 | 16384 | 0 | 1 | 8 | 210.6 |
| TP=2 CP=4 DP=2 | 32768 | 0 | 1 | 8 | 203.7 |
| TP=2 CP=8 DP=1 | 65536 | 0 | 1 | 8 | 192.2 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-27B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=0 bash tune_27b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=16384 NUM_IMAGES=0 CP=2 bash tune_27b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=32768 NUM_IMAGES=0 CP=4 bash tune_27b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=65536 NUM_IMAGES=0 CP=8 bash tune_27b.sh
```

The previous TP=1, 4k-base, headwise results at 4096/8192/16384/32768 were 228.6/216.9/193.9/184.3. They are kept for reference only and have not been re-measured on the current stack.

**35B-A3B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 EP=16 CP=1 DP=16 | 4096 | 0 | 1 | 8 | 117.9‡ |
| TP=1 EP=16 CP=1 DP=16 | 8192 | 0 | 1 | 8 | 133.2‡ |
| TP=1 EP=16 CP=2 DP=8 | 16384 | 0 | 1 | 8 | 119.6† |
| TP=1 EP=16 CP=4 DP=4 | 32768 | 0 | 1 | 8 | 116.2† |
| TP=1 EP=16 CP=8 DP=2 | 65536 | 0 | 1 | 8 | 118.6† |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-35B-A3B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=0 ENABLE_EP_OVERLAP=1 bash tune_35b_a3b.sh

NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=0 ENABLE_EP_OVERLAP=1 bash tune_35b_a3b.sh

ENABLE_CUDA_GRAPH=0 NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=16384 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=2,ep=16,dp=8,etp=1,pp=1,rank_offset=0" bash tune_35b_a3b.sh

ENABLE_CUDA_GRAPH=0 NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=32768 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=4,ep=16,dp=4,etp=1,pp=1,rank_offset=0" bash tune_35b_a3b.sh

ENABLE_CUDA_GRAPH=0 NNODES=2 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=65536 NUM_IMAGES=0 BEST_LANG="language=tp=1,cp=8,ep=16,dp=2,etp=1,pp=1,rank_offset=0" bash tune_35b_a3b.sh
```

`†` = measured with CUDA Graph off (`ENABLE_CUDA_GRAPH=0`). The chunkwise CP path runs with graph off, and some configurations also hang during CUDA Graph capture (previously 9B CP=4/32768, 9B CP=8/65536, 35B-A3B CP=8/65536). The corresponding launch commands set the variable.

`‡` = measured with EP overlap (`ENABLE_EP_OVERLAP=1`); only the pure-text CP=1 rows satisfy its constraints.

> **Refresh status (2026-11-03).** All dense rows were re-measured on the current stack with the full optimization set above, which the scripts apply by default: the 2B/4B/9B text-only and image-heavy rows, their CP grids, and the 27B TP=2 8k-base grid including CP=8 at 65536. The 35B-A3B rows were re-measured on the same day: all four base rows, the two pure-text CP=1 rows of the CP table (with EP overlap), and the CP=2/4/8 rows (CUDA Graph off). Every 35B-A3B number above comes from that sweep.

All dense results above were measured with the full dense optimization set, which the tune scripts apply by default: `FLA_CACHE_MODE=default`, `MEGATRON_SWIGLU_USE_CUDAC=1`, `PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `NVTE_CPU_OFFLOAD_V1=1`, `NVTE_USE_CUTLASS_GROUPED_GEMM=1`, and the PCCL communication knobs (`PCCL_CTA_POLICY`, `PCCL_GRAPH_REGISTER=0`). The fused pre-GDN kernel and the chunkwise CP dispatch are also passed by the scripts, so no command block needs to repeat them.

The 35B-A3B rows additionally run the MoE set: DeepEP flex dispatcher (`--moe-deepep-num-sms 20`, `--enable-deepep-autotune`), `MEGATRON_MOE_TOPK_RECONSTRUCT=triton`, `--enable-grad-overlap` and TE cross-entropy fusion. `ENABLE_EP_OVERLAP=1` turns on the MIMO EP-overlap schedule for the rows that qualify. The PCCL copy engine (`ENABLE_COPY_ENGINE=1`) was measured on these rows and left off: on the 4096/0 row it cost about 5% (5.55 s / 111.7 TFLOP/s with CE versus 5.26 s / 117.9 TFLOP/s without).

## Qwen3.5-122B-A10B (MoE, FSDP)

122B-A10B is trained with FSDP. The MIMO entrypoint rejects it ("FSDP is not yet
supported for MegatronMIMO models"), so `tune_122b_fsdp.sh` drives the standard
VLM entrypoint with the `122b_a10b` recipe. The layout is TP=1, PP=1, EP=16 and
DP=64 over eight nodes; FSDP shards parameters, gradients and optimizer state
across those 64 ranks, so the fp32 master weights and Adam moments that forced
`--optimizer-cpu-offload` under DDP stay on the devices. gbs = MBS(1) x DP(64) x
GA(2) = 128. A CP cell shrinks DP to 64/CP and runs the chunkwise GDN
context-parallel path that the recipe selects by default.

The script keeps the recipe's 256x256 image resolution and a default of one image
per sample, so the image rows are lighter in the vision tower than the dense
grids above; the `Imgs` column is the count, the resolution is fixed by the
script.

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 EP=16 DP=64 | 4096 | 0 | 1 | 2 | — |
| TP=1 EP=16 DP=64 | 4096 | 2 | 1 | 2 | — |
| TP=1 EP=16 DP=64 | 8192 | 0 | 1 | 2 | — |
| TP=1 EP=16 DP=64 | 8192 | 4 | 1 | 2 | — |
| TP=1 EP=16 CP=2 DP=32 | 16384 | 0 | 1 | 2 | — |
| TP=1 EP=16 CP=4 DP=16 | 32768 | 0 | 1 | 2 | — |
| TP=1 EP=16 CP=8 DP=8 | 65536 | 0 | 1 | 2 | — |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-122B-A10B"

# Run the same command on all eight nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=0 bash tune_122b_fsdp.sh

NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=4096 NUM_IMAGES=2 bash tune_122b_fsdp.sh

NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=0 bash tune_122b_fsdp.sh

NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=8192 NUM_IMAGES=4 bash tune_122b_fsdp.sh

NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=16384 NUM_IMAGES=0 CP=2 bash tune_122b_fsdp.sh

NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=32768 NUM_IMAGES=0 CP=4 bash tune_122b_fsdp.sh

NNODES=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> SEQ_LEN=65536 NUM_IMAGES=0 CP=8 bash tune_122b_fsdp.sh
```

The 122B rows are the newest addition and the first sweep is still running, so
the TFLOP/s column is filled from that sweep rather than from the earlier DDP
runs. Activation memory is the binding constraint at this size, so the script
exposes the recompute policy (`full` from 8192 tokens up, `none` below, both
derived from `SEQ_LEN`; `selective` frees about 9 GiB per microbatch of the
~24 GiB activation set at roughly 0.1 s per step) and keeps the TE-scoped CUDA
Graph and fine-grained offload off unless `ENABLE_TE_GRAPH=1` is set.

## Files

| File | Description |
|------|-------------|
| `train_qwen35_vl_mimo.py` | MegatronMIMO training entrypoint. |
| `train_qwen35_vl_vlm.py` | Standard VLM training entrypoint. |
| `tune_common.sh` | Shared launcher sourced by the six `tune_*.sh` scripts: config resolution, common environment and `run_exp`. |
| `tune_2b.sh` | MFU tuning: Qwen3.5-VL 2B dense (MIMO, 1 node). |
| `tune_4b.sh` | MFU tuning: Qwen3.5-VL 4B dense (MIMO, 1 node). |
| `tune_9b.sh` | MFU tuning: Qwen3.5-VL 9B dense (MIMO, 1 node). |
| `tune_27b.sh` | MFU tuning: Qwen3.5-VL 27B dense (VLM, 2 nodes). |
| `tune_35b_a3b.sh` | MFU tuning: Qwen3.5-VL 35B-A3B MoE (MIMO, 2 nodes). |
| `tune_122b_fsdp.sh` | MFU tuning: Qwen3.5-VL 122B-A10B MoE (VLM + FSDP, 8 nodes). |

## Common Options

| Variable | Meaning |
|----------|---------|
| `HF_MODEL` | Hugging Face model path or local checkpoint. |
| `DATASET_ROOT` | Dataset root directory. |
| `SEQ_LEN` | Sequence length. |
| `NUM_IMAGES` | Number of images per sample (`0` for text-only). |
| `IMAGE_SIZE_W` / `IMAGE_SIZE_H` | Image resolution. |
| `MBS` / `GA` | Micro-batch size and gradient accumulation. |
| `BEST_LANG` / `BEST_IMG` | MIMO parallelism spec for language and image components. |
| `TP` / `CP` / `EP` | Tensor / context / expert parallel size (`tune_27b.sh`, `tune_122b_fsdp.sh`). |
| `RECOMPUTE_MODE` | Activation recompute policy for `tune_122b_fsdp.sh`: `full`, `selective` or `none`. Defaults to `full` at `SEQ_LEN>=8192` and `none` below (8k at `none` OOMs the first forward); an explicit value always wins. |
| `EXTRA_ARGS` | Additional entrypoint flags appended to the training command. The 2B/4B/9B/27B/35B-A3B scripts already pass `--linear-cp-mode chunkwise --gdn-fused-pre-gdr`, so this is only needed for extra overrides. |
| `ENABLE_CUDA_GRAPH` | CUDA Graph toggle, `1` by default; set `0` for CP>1 chunkwise runs (the `†` configurations). |
| `ENABLE_EP_OVERLAP` | MIMO EP-overlap schedule (`tune_35b_a3b.sh`), `0` by default. Requires pure text, language TP=CP=PP=1 and the DeepEP dispatcher (`‡` rows). Dropped when `ENABLE_MEGAMOE=1`. |
| `ENABLE_MEGAMOE` / `MEGAMOE_BACKEND` | `tune_35b_a3b.sh`: fused TE MoE megakernel (`te_ppu_rtc`), `0` by default. See the MegaMoE paragraph under MoE Models for the constraints. |
| `MEGAMOE_CONFLICT_OK` | `tune_35b_a3b.sh`: comma-separated switches (`ep_overlap`, `delay_wgrad`, `shared_expert_overlap`, `fp8`, `moe_expert_rank_capacity_factor`, `full_offload`, `fine_grained_offload`) that abort the run instead of being dropped when MegaMoE is on. |
| `FLA_CACHE_MODE` | FLA kernel cache mode, defaults to `default`. |
| `MEGATRON_SWIGLU_USE_CUDAC` | SwiGLU CUDA-C kernel toggle, defaults to `1`. |
| `ENABLE_COPY_ENGINE` | PCCL copy-engine mode; `0` (default) sets `PCCL_CTA_POLICY=0x1`, `1` sets `PCCL_CTA_POLICY=2` and enables the CE reduce-scatter. The 35B-A3B rows above run with it off. |
| `PCCL_RAS_ENABLE` | PCCL RAS thread, `0` by default: libpccl 2.2.0 RAS reads a corrupted host-side hash table after a cold inductor compile (`PCCL RAS` thread, segfault at `libpccl+0x1bfd4d`). Set `1` only when diagnosing PCCL itself. |
| `TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL` | `0` by default; keeps inductor compilation synchronous so a forked compile worker cannot deadlock with PCCL comm threads. |

The scripts also set PPU/PyTorch optimizations such as `PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `NVTE_CPU_OFFLOAD_V1=1`, and `NVTE_USE_CUTLASS_GROUPED_GEMM=1` by default.
