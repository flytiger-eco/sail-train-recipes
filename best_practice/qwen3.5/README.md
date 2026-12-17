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
| Metric | Avg TFLOP/s/GPU, averaged over post-warmup iterations (iter > 10) |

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

## Variable-length SFT on LLaVA-NeXT

The five `tune_varlen_*.sh` launchers use BF16, dynamic CP, ZeRO-2 (`optim_grads`), logical MBS 12 and GA 8. PP and static CP are 1. The cap below is the token budget per rank for dynamic packing. On the reference corpus the fastest measured configurations used CP1 packs. Rows spanning multiple ranks use native GDN headwise CP, which is supported by the FLA build in this image.

| Launcher | Nodes × PPUs | TP / DP / EP | Global batch | Tokens per rank | Packing and compute |
|---|---:|---:|---:|---:|---|
| `tune_varlen_2b.sh` | 1 × 8 | 1 / 8 / 1 | 768 | 16,384 | Native planner, vocabulary projection at supervised positions |
| `tune_varlen_4b.sh` | 1 × 8 | 1 / 8 / 1 | 768 | 12,288 | Balance ranks within each logical microbatch, supervised projection |
| `tune_varlen_9b.sh` | 1 × 8 | 1 / 8 / 1 | 768 | 10,240 | Native planner, supervised projection |
| `tune_varlen_27b.sh` | 2 × 8 | 2 / 8 / 1 | 768 | 8,192 | 24-layer block recompute, FP32 gradient reduction, TE vocabulary-parallel cross-entropy |
| `tune_varlen_35b_a3b.sh` | 2 × 8 | 1 / 16 / 16 | 1,536 | 10,240 | All-to-all, balanced logical microbatches, supervised projection, no activation recompute |

From this directory in the TE 2.21.0 container, run `bash tune_varlen_4b.sh` for a single-node example. For a two-node run, start `MASTER_ADDR=<rank-0-IP> RANK=0 bash tune_varlen_27b.sh` on the first node and the same command with `RANK=1` on the second. Set `DYNAMIC_CP=0` on every node to use ordinary in-batch packing with the same sampler and per-token loss. Set `PRINT_COMMAND_ONLY=1` to inspect the launch command. Core and Bridge come from the active container environment.

The launchers use the Megatron `single` sampler, zero data-loader workers and TE fused cross-entropy. With the reference LLaVA-NeXT dataset and sequence length 8,192, each node caches native image and text tensors in `/dev/shm/qwen35_te218_paired`. The first run builds its index and needs about 20 GiB for the sample tensors. Set `PACK_PREPARED_CACHE` to another writable directory or set it to an empty string on every node to process live inputs. Other datasets and sequence lengths use live preprocessing. The 27B and 35B-A3B launchers use a recipe-local worker to give each rank its own Triton cache on multi-node runs. The Dockerfile clones the SAIL Megatron-LM `dev` branch and applies the three companion patches to Megatron-Bridge. Pass `--build-arg MEGATRON_LM_DEV_SHA=<dev HEAD>` to verify the Core revision and refresh the Docker cache when it changes. The image installs the FlyTiger Transformer Engine 2.21.0 wheel for PyTorch 2.13 and SDK 2.2.1. Bridge uses the in-process restart API from `nvidia-resiliency-ext==0.7.0`. With the TP2 27B Dynamic CP recipe, SAIL Core defers ordered gradient reduction to preserve collective ordering.

## Reproduce mixed Dynamic CP with synthetic images and text

Run [generate_varlen_mock.py](generate_varlen_mock.py) once on CPU inside the variable-length recipe image. The script needs the patched Bridge, SAIL Core and the processor for the selected model. Use `--processor /path/to/processor` for an offline copy. No model weights or input dataset are needed for generation.

The global batch size is `DP × MBS × GA` with base CP1. Set `--dp` to the data parallel size, not the number of devices or experts. With MBS12 and GA2, the reference settings are:

| Model | Devices | TP | DP | Samples per step | Rows for 6 steps |
|---|---:|---:|---:|---:|---:|
| 2B, 4B, 9B | 8 | 1 | 8 | 192 | 1,152 |
| 27B | 16 | 2 | 8 | 192 | 1,152 |
| 35B-A3B | 16 | 1 | 16 | 384 | 2,304 |

For a given length cap, the four DP8 reference runs share the same sample order. TP2 uses two devices per replica on 27B. EP4 on 35B-A3B does not divide the input batch by four. The DP16 run uses a separately sampled 384-row batch so its mixed rounds are valid for 16 ranks. The model name selects a processor for token calibration. The planner uses the topology, batch size, length limits and seed.

From `best_practice/qwen3.5`, choose a new output directory visible to all nodes. This example prepares both lengths for 35B-A3B:

```bash
export MOCK_ROOT=/path/to/shared/mock
for length in 16384 32768; do
    CUDA_VISIBLE_DEVICES="" python generate_varlen_mock.py \
        --model-size 35b_a3b --dp 16 --mbs 12 --ga 2 --train-iters 6 \
        --seq-length "$length" --max-seqlen-per-rank 8192 --seed 20261215 \
        --output-dir "$MOCK_ROOT/dp16-$length"
done
```

The generator embeds a 112×112 PNG in each conversation and adjusts the number of repeated words until the Bridge adapter reports the requested token count, including the image, chat template and answer. `train.jsonl` is self-contained. `lengths.csv` records calibrated lengths and supervised token counts. `plan.json` records the expected per-step lengths, prototype indices, CP sizes by DP rank and one-based mixed round numbers. Training reads only `train.jsonl`.

The generator uses Core's packing-aware scheduler to select batches. The 16K workload mixes CP1 and CP2 in at least one round per step. The 32K workload mixes CP1, CP2 and CP4. Each step can also have other rounds. This is a synthetic coverage test. The plan does not force runtime placement or predict production throughput. Preserve the single sampler, row order, base CP1, rank budget, batch size and DP topology when reproducing a plan. Custom batches use a bounded search and may have no suitable mixed schedule.

To train, use the normal model checkpoint and container settings. Run the following on both nodes with the same `MOCK_ROOT`, setting `RANK` to 0 or 1 and `MASTER_ADDR` to the rank-0 host. Use a fresh output directory for each run.

```bash
export NNODES=2 NPROC=8 TP=1 PP=1 CP=1 EP=4
export MBS=12 GA=2 TRAIN_ITERS=6 DYNAMIC_CP=1 MIN_DYNAMIC_CP=1
export MAX_SEQLEN_PER_RANK=8192 SEQ_LEN=32768  # or 16384
export DATA_DIR="$MOCK_ROOT/dp16-$SEQ_LEN" SCHEMA_ADAPTER=none
export FSDP=1 ENABLE_FSDP=1 FSDP_SHARDING_STRATEGY=optim_grads GRAD_OVERLAP=1
export OUTPUT_DIR="$MOCK_ROOT/run-35b-$SEQ_LEN"
bash tune_varlen_35b_a3b.sh
```

For a single-node 2B run, start in a fresh shell:

```bash
export MOCK_ROOT=/path/to/shared/mock
export SEQ_LEN=32768
export DATA_DIR="$MOCK_ROOT/dp8-$SEQ_LEN" SCHEMA_ADAPTER=none
CUDA_VISIBLE_DEVICES="" python generate_varlen_mock.py \
    --model-size 2b --dp 8 --seq-length "$SEQ_LEN" --output-dir "$DATA_DIR"
export NNODES=1 NPROC=8 RANK=0 MASTER_ADDR=127.0.0.1 TP=1 PP=1 CP=1
export MBS=12 GA=2 TRAIN_ITERS=6 DYNAMIC_CP=1 MIN_DYNAMIC_CP=1 MAX_SEQLEN_PER_RANK=8192
export FSDP=1 ENABLE_FSDP=1 FSDP_SHARDING_STRATEGY=optim_grads GRAD_OVERLAP=1
export OUTPUT_DIR="$MOCK_ROOT/run-2b-$SEQ_LEN"
bash tune_varlen_2b.sh
```

For 4B, 9B or 27B, use the matching processor and launcher, a fresh directory and the topology in the table. For 27B, generate once and launch on both nodes with their respective ranks. To check the planner without training, run `python -m unittest test_generate_varlen_mock` in the same directory.

The 2B launcher now defaults to 16,384 tokens per rank. The explicit 8,192 above
reproduces the original CP coverage. Use 16,384 for the throughput profile. The
16K workload then uses CP1 and the 32K workload uses CP1 and CP2.

### Experimental 27B Dynamic CP with ZeRO-3

Keep the TP2 ZeRO-2 default for general data. The TP1 ZeRO-3 profile requires
a rebuilt image with Core `SequencePackingPlan.validate_pack_coverage` and the
matching Bridge patch. Until the Core change lands in `dev`, build with
`--build-arg MEGATRON_LM_BRANCH=feat/packed-fsdp-coverage`. Generate the same
192-sample global batches as the DP8 reference. Launch in a fresh shell on each node with the same `MASTER_ADDR`,
the local `RANK` (0 or 1), and the shared `DATA_DIR` set.

```bash
SEQ_LEN=32768 TRAIN_ITERS=6 FSDP_SHARDING_STRATEGY=optim_grads_params bash tune_varlen_27b.sh
```

This selects TP1, DP16, MBS6, GA2, 4,096 tokens per rank and no activation
recomputation. Explicit environment overrides take precedence. Every pack on
every rank must include a visual sample so sharded vision weights are gathered
in the same order. Empty and text-only packs stop the step before routing.
Use ZeRO-2 for those workloads. Short benchmark runs showed gradient norm
differences with frozen weights, so convergence parity is still unverified.

The benchmark used cached preprocessing. The examples above reproduce the input workload with live preprocessing. Use the same cache settings and software revisions for throughput comparisons.

## Performance Results

Image resolution: 1920x1080 unless stated otherwise.

### Dense Models

**2B model** (1 node, 8 GPUs):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 4096 | 0 | 1 | 8 | 181.6 |
| TP=1 DP=8 | 4096 | 2 | 1 | 8 | 141.9 |
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 198.4 |
| TP=1 DP=8 | 8192 | 4 | 1 | 8 | 148.8 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-2B"

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=2 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=4 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh
```

**4B model** (1 node, 8 GPUs):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 4096 | 0 | 1 | 8 | 188.1 |
| TP=1 DP=8 | 4096 | 2 | 1 | 8 | 156.6 |
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 202.8 |
| TP=1 DP=8 | 8192 | 4 | 1 | 8 | 164.9 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-4B"

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=2 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=4 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh
```

**9B model** (1 node, 8 GPUs):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 4096 | 0 | 1 | 8 | 236.3 |
| TP=1 DP=8 | 4096 | 2 | 1 | 8 | 173.6 |
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 247.1 |
| TP=2 DP=4 | 8192 | 4 | 1 | 8 | 171.3 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-9B"

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=2 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=4 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=2,cp=1,ep=1,dp=4,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh
```

**27B model** (2 nodes, 16 GPUs, +FSDP):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=2 DP=8 +FSDP | 4096 | 0 | 1 | 8 | 201.3 |
| TP=2 DP=8 +FSDP | 4096 | 2 | 1 | 8 | 174.1 |
| TP=2 DP=8 +FSDP | 8192 | 0 | 1 | 8 | 214.8 |
| TP=2 DP=8 +FSDP | 8192 | 4 | 1 | 8 | 185.0 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-27B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 TP=2 CP=1 bash tune_27b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=2 SEQ_LEN=4096 MBS=1 GA=8 TP=2 CP=1 bash tune_27b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 TP=2 CP=1 bash tune_27b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=4 SEQ_LEN=8192 MBS=1 GA=8 TP=2 CP=1 bash tune_27b.sh
```

### MoE Models

**35B-A3B model** (2 nodes, 16 GPUs, MIMO):

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 EP=16 DP=16 | 4096 | 0 | 1 | 8 | 94.9 |
| TP=1 EP=16 DP=16 | 4096 | 2 | 1 | 8 | 102.0 |
| TP=1 EP=16 DP=16 | 8192 | 0 | 1 | 8 | 106.3 |
| TP=1 EP=16 DP=16 | 8192 | 4 | 1 | 8 | 92.6 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-35B-A3B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=16,dp=16,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=2 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=16,dp=16,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=16,dp=16,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=4 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=2,cp=1,ep=16,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=2,cp=1,dp=8,rank_offset=0" bash tune_35b_a3b.sh
```

> Multi-node runs: launch the same command on each node with the correct `RANK` and the same `MASTER_ADDR`/`MASTER_PORT`.
> All tuning scripts share the same environment variables. Override them as needed.
> Logs are written to `$OUTPUT_DIR/<tag>/train_node${RANK}.log`.

## Long-Sequence Extension (Context Parallel)

Context Parallel (CP) splits the sequence across GPUs, extending the total sequence length while keeping the per-GPU sequence length fixed. The related optimizations ship as patches applied to the Megatron-LM submodule (`3rdparty/Megatron-LM`) by `dockers/Dockerfile.Qwen35`.

**`dockers/patches/qwen35-gdn-chunkwise-cp.patch`** (Megatron-LM side: GDN context-parallel backport + head-pack optimization):

- `ssm/gated_delta_net/gdn.py` (L131): `linear_cp_mode` dispatch — two CP modes are available: chunkwise (sequence sharding + CP-aware linear kernels) and headwise (Ulysses-style head all-to-all).
- `ssm/gdn_head_pack.py` (L211): vectorized head-pack CUDA kernel — packs head segments with 16-byte vectorized memory access before the headwise all-to-all, replacing the `index_select` gather with a single unsegmented a2a.
- `ssm/gated_delta_net/common.py` (L698): falls back to the generic head-perm path when a segment is not 16-byte aligned (e.g. the gate segment of 9B CP8), keeping every configuration usable.

**`dockers/patches/qwen35-gdn-fused-pre-gdr.patch`** (fused pre-GDR kernel, enabled with `--gdn-fused-pre-gdr`, off by default):

- `fusions/fused_pre_gated_delta_rule.py` (L2571): fuses causal_conv1d + SiLU after the GDN projection, QK l2-norm, and g/beta computation into a small number of triton kernels; the gate output is returned as a strided view without materialization, reducing elementwise kernels and intermediate copies.

> Note: the `ssm/gdn_head_pack.py` optimization has a large impact on compute efficiency. The M890 has relatively few CUDA cores, so native kernels of this kind are at a disadvantage; the vectorized memory access mitigates the problem. However, when the linear head count per rank after CP sharding no longer satisfies the vectorization requirements, the code falls back to the original implementation and efficiency degrades.

**2B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 16384 | 0 | 1 | 8 | 202.8 |
| TP=1 CP=2 DP=4 | 32768 | 0 | 1 | 8 | 168.6 |
| TP=1 CP=4 DP=2 | 65536 | 0 | 1 | 8 | **138.6** |
| TP=1 CP=8 DP=1 | 131072 | 0 | 1 | 8 | **131.0** |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-2B"

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=16384 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=32768 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=2,ep=1,dp=4,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=65536 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=4,ep=1,dp=2,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=131072 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=8,ep=1,dp=1,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_2b.sh
```

**4B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 202.8 |
| TP=1 CP=2 DP=4 | 16384 | 0 | 1 | 8 | 178.0 |
| TP=1 CP=4 DP=2 | 32768 | 0 | 1 | 8 | 164.5 |
| TP=1 CP=8 DP=1 | 65536 | 0 | 1 | 8 | **140.1** |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-4B"

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=16384 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=2,ep=1,dp=4,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=32768 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=4,ep=1,dp=2,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=65536 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=8,ep=1,dp=1,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_4b.sh
```

**9B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=8 | 8192 | 0 | 1 | 8 | 247.1 |
| TP=1 CP=2 DP=4 | 16384 | 0 | 1 | 8 | 222.6 |
| TP=1 CP=4 DP=2 | 32768 | 0 | 1 | 8 | 207.0† |
| TP=1 CP=8 DP=1 | 65536 | 0 | 1 | 8 | **177.9†** |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-9B"

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh

NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=16384 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=2,ep=1,dp=4,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh

ENABLE_CUDA_GRAPH=0 NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=32768 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=4,ep=1,dp=2,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh

ENABLE_CUDA_GRAPH=0 NNODES=1 NPROC=8 IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=65536 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=8,ep=1,dp=1,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=8,rank_offset=0" bash tune_9b.sh
```

**27B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 DP=16 | 4096 | 0 | 1 | 8 | 228.6 |
| TP=1 CP=2 DP=8 | 8192 | 0 | 1 | 8 | 216.9 |
| TP=1 CP=4 DP=4 | 16384 | 0 | 1 | 8 | 193.9 |
| TP=1 CP=8 DP=2 | 32768 | 0 | 1 | 8 | 184.3 |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-27B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 TP=1 CP=1 bash tune_27b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 TP=1 CP=2 bash tune_27b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=16384 MBS=1 GA=8 TP=1 CP=4 bash tune_27b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=32768 MBS=1 GA=8 TP=1 CP=8 bash tune_27b.sh
```

**35B-A3B model**

| Mode | Seq | Imgs | MBS | GA | Avg TFLOP/s/GPU |
|:---:|:---:|:---:|:---:|:---:|:---:|
| TP=1 EP=16 CP=1 DP=16 | 4096 | 0 | 1 | 8 | 94.9 |
| TP=1 EP=16 CP=1 DP=16 | 8192 | 0 | 1 | 8 | 106.3 |
| TP=1 EP=16 CP=2 DP=8 | 16384 | 0 | 1 | 8 | 93.5 |
| TP=1 EP=16 CP=4 DP=4 | 32768 | 0 | 1 | 8 | 91.9 |
| TP=1 EP=16 CP=8 DP=2 | 65536 | 0 | 1 | 8 | 95.0† |

Command:

```bash
export HF_MODEL="Qwen/Qwen3.5-35B-A3B"

# Run the same command on both nodes; only RANK differs. MASTER_ADDR is always the eth0 IP of the rank-0 node.
NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=4096 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=16,dp=16,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=8192 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=1,ep=16,dp=16,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=16384 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=2,ep=16,dp=8,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=32768 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=4,ep=16,dp=4,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh

ENABLE_CUDA_GRAPH=0 NNODES=2 NPROC=8 RANK=0 MASTER_ADDR=<MASTER_ADDR> MASTER_PORT=<MASTER_PORT> IMAGE_SIZE_W=1920 IMAGE_SIZE_H=1080 NUM_IMAGES=0 SEQ_LEN=65536 MBS=1 GA=8 BEST_LANG="language=tp=1,cp=8,ep=16,dp=2,etp=1,pp=1,rank_offset=0" BEST_IMG="images=tp=1,cp=1,dp=16,rank_offset=0" bash tune_35b_a3b.sh
```

`†` = CUDA Graph off: these configurations hang during CUDA Graph capture and were re-run with `ENABLE_CUDA_GRAPH=0` (9B CP=4/32768, 9B CP=8/65536, 35B-A3B CP=8/65536). The corresponding launch commands already set the variable.

All results above were measured with `PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1`, which is set inside the tune scripts — no need to set it on the command line.

## Files

| File | Description |
|------|-------------|
| `train_qwen35_vl_mimo.py` | MegatronMIMO training entrypoint. |
| `train_qwen35_vl_vlm.py` | Standard VLM training entrypoint. |
| `tune_2b.sh` | MFU tuning: Qwen3.5-VL 2B dense (MIMO, 1 node). |
| `tune_4b.sh` | MFU tuning: Qwen3.5-VL 4B dense (MIMO, 1 node). |
| `tune_9b.sh` | MFU tuning: Qwen3.5-VL 9B dense (MIMO, 1 node). |
| `tune_27b.sh` | MFU tuning: Qwen3.5-VL 27B dense (VLM, 2 node). |
| `tune_35b_a3b.sh` | MFU tuning: Qwen3.5-VL 35B-A3B MoE (MIMO, 2 nodes). |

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
| `TP` / `CP` | Tensor / context parallel size (`tune_27b.sh`). |
| `ENABLE_CUDA_GRAPH` | CUDA Graph toggle, `1` by default; set `0` for the `†` configurations above. |

The scripts also set PPU/PyTorch optimizations such as `PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `NVTE_CPU_OFFLOAD_V1=1`, and `NVTE_USE_CUTLASS_GROUPED_GEMM=1` by default.
