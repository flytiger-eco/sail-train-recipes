[← Qwen3.5-VL](../../best_practice/qwen3.5/README.md) · [Fixed-length benchmarks](benchmarks.md)

# Variable-length SFT

The `tune_*.sh` launchers call [train_qwen35_varlen.py](../../best_practice/qwen3.5/sft/train_qwen35_varlen.py) through Megatron-Bridge. Dynamic CP packs the global batch across ranks by default. Set `DYNAMIC_CP=0` for in-batch packing.

## Prepare the Bridge image

Build [Dockerfile.Qwen35_varlen_dcp_fsdp](../../dockers/Dockerfile.Qwen35_varlen_dcp_fsdp) from the repository root.

```bash
docker build -f dockers/Dockerfile.Qwen35_varlen_dcp_fsdp -t ppu-qwen35-varlen:M890 .
```

Run the image with the repository, dataset, model cache and checkpoint mounted. Use paths visible inside the container.

| Input | What to provide |
|---|---|
| `DATA_DIR` | Directory containing `train.jsonl` and access to the images referenced by the conversations. |
| `SCHEMA_ADAPTER` | `none` for typed LLaVA-NeXT conversations or `cord_v2` for converted CORD-v2 data. |
| `HF_HOME` | Local Hugging Face cache with the model files. The launchers default to offline mode. |
| `PRETRAINED_CHECKPOINT` | For SFT, explicitly select a converted Megatron checkpoint matching the model and sharding layout. |

## Run 2B SFT

**This command starts training.** SFT launchers reject `TUNE_DRY_RUN=1`.
From the repository root inside the Bridge container, replace the example paths with your mounts.

```bash
cd best_practice/qwen3.5/sft
export DATA_DIR=/data/llava-next/json
export HF_HOME=/models/hf-cache
export PRETRAINED_CHECKPOINT=/checkpoints/Qwen3.5-2B-fsdp-dtensor
bash tune_2b.sh
```

Other launchers cover [4B](../../best_practice/qwen3.5/sft/tune_4b.sh), [9B](../../best_practice/qwen3.5/sft/tune_9b.sh), [27B](../../best_practice/qwen3.5/sft/tune_27b.sh) and [35B-A3B](../../best_practice/qwen3.5/sft/tune_35b_a3b.sh).
Check each script's node count and checkpoint defaults. Without a checkpoint, the Python entry point selects pretraining from random initialization.

## Variable-length SFT on LLaVA-NeXT

The five `tune_*.sh` launchers use BF16, dynamic CP, ZeRO-2 (`optim_grads`), logical MBS 12 and GA 8. PP and static CP are 1. The cap below is the token budget per rank for dynamic packing. On the reference corpus the fastest measured configurations used CP1 packs. Rows spanning multiple ranks use native GDN headwise CP, which is supported by the FLA build in this image.

| Launcher | Nodes × PPUs | TP / DP / EP | Global batch | Tokens per rank | Packing and compute |
|---|---:|---:|---:|---:|---|
| `tune_2b.sh` | 1 × 8 | 1 / 8 / 1 | 768 | 16,384 | Native planner, vocabulary projection at supervised positions |
| `tune_4b.sh` | 1 × 8 | 1 / 8 / 1 | 768 | 12,288 | Balance ranks within each logical microbatch, supervised projection |
| `tune_9b.sh` | 1 × 8 | 1 / 8 / 1 | 768 | 10,240 | Native planner, supervised projection |
| `tune_27b.sh` | 2 × 8 | 2 / 8 / 1 | 768 | 8,192 | 24-layer block recompute, FP32 gradient reduction, TE vocabulary-parallel cross-entropy |
| `tune_35b_a3b.sh` | 2 × 8 | 1 / 16 / 4 | 1,536 | 10,240 | All-to-all, supervised projection, no activation recompute. Set `EP=16` to use 16 expert ranks. |

From `best_practice/qwen3.5/sft` in the TE 2.21.0 container, run `bash tune_4b.sh` for a single-node example. For a two-node run, start `MASTER_ADDR=<rank-0-IP> RANK=0 bash tune_27b.sh` on the first node and the same command with `RANK=1` on the second. Set `DYNAMIC_CP=0` on every node to use ordinary in-batch packing with the same sampler and per-token loss. Set `PRINT_COMMAND_ONLY=1` to inspect the launch command. Core and Bridge come from the active container environment.

The launchers use the Megatron `single` sampler, zero data-loader workers and TE fused cross-entropy. With the reference LLaVA-NeXT dataset and sequence length 8,192, each node caches native image and text tensors in `/dev/shm/qwen35_te218_paired`. The first run builds its index and needs about 20 GiB for the sample tensors. Set `PACK_PREPARED_CACHE` to another writable directory or set it to an empty string on every node to process live inputs. Other datasets and sequence lengths use live preprocessing. The 27B and 35B-A3B launchers use a recipe-local worker to give each rank its own Triton cache on multi-node runs. The Dockerfile clones the SAIL Megatron-LM `dev` branch and applies the three companion patches to Megatron-Bridge. Pass `--build-arg MEGATRON_LM_DEV_SHA=<dev HEAD>` to verify the Core revision and refresh the Docker cache when it changes. The image installs the FlyTiger Transformer Engine 2.21.0 wheel for PyTorch 2.13 and SDK 2.2.1. Bridge uses the in-process restart API from `nvidia-resiliency-ext==0.7.0`. With the TP2 27B Dynamic CP recipe, SAIL Core defers ordered gradient reduction to preserve collective ordering.

## Reproduce mixed Dynamic CP with synthetic images and text

Run [generate_varlen_mock.py](../../best_practice/qwen3.5/sft/generate_varlen_mock.py) once on CPU inside the variable-length recipe image. The script needs the patched Bridge, SAIL Core and the processor for the selected model. Use `--processor /path/to/processor` for an offline copy. No model weights or input dataset are needed for generation.

The global batch size is `DP × MBS × GA` with base CP1. Set `--dp` to the data parallel size, not the number of devices or experts. With MBS12 and GA2, the reference settings are:

| Model | Devices | TP | DP | Samples per step | Rows for 6 steps |
|---|---:|---:|---:|---:|---:|
| 2B, 4B, 9B | 8 | 1 | 8 | 192 | 1,152 |
| 27B | 16 | 2 | 8 | 192 | 1,152 |
| 35B-A3B | 16 | 1 | 16 | 384 | 2,304 |

For a given length cap, the four DP8 reference runs share the same sample order. TP2 uses two devices per replica on 27B. EP4 on 35B-A3B does not divide the input batch by four. The DP16 run uses a separately sampled 384-row batch so its mixed rounds are valid for 16 ranks. The model name selects a processor for token calibration. The planner uses the topology, batch size, length limits and seed.

From `best_practice/qwen3.5/sft`, choose a new output directory visible to all nodes. This example prepares both lengths for 35B-A3B:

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
bash tune_35b_a3b.sh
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
bash tune_2b.sh
```

For 4B, 9B or 27B, use the matching processor and launcher, a fresh directory and the topology in the table. For 27B, generate once and launch on both nodes with their respective ranks. To check the planner without training, run `python -m unittest test_generate_varlen_mock` in the same directory.

The 2B launcher now defaults to 16,384 tokens per rank. The explicit 8,192 above
reproduces the original CP coverage. Use 16,384 for the throughput profile. The
16K workload then uses CP1 and the 32K workload uses CP1 and CP2.

## Experimental 27B Dynamic CP with ZeRO-3

Keep the TP2 ZeRO-2 default for general data. The TP1 ZeRO-3 profile requires
a rebuilt image with Core `SequencePackingPlan.validate_pack_coverage` and the
matching Bridge patch. Until the Core change lands in `dev`, build with
`--build-arg MEGATRON_LM_BRANCH=feat/packed-fsdp-coverage`. Generate the same
192-sample global batches as the DP8 reference. Launch in a fresh shell on each node with the same `MASTER_ADDR`,
the local `RANK` (0 or 1), and the shared `DATA_DIR` set.

```bash
SEQ_LEN=32768 TRAIN_ITERS=6 FSDP_SHARDING_STRATEGY=optim_grads_params bash tune_27b.sh
```

This selects TP1, DP16, MBS6, GA2, 4,096 tokens per rank and no activation
recomputation. Explicit environment overrides take precedence. Every pack on
every rank must include a visual sample so sharded vision weights are gathered
in the same order. Empty and text-only packs stop the step before routing.
Use ZeRO-2 for those workloads. Short benchmark runs showed gradient norm
differences with frozen weights, so convergence parity is still unverified.

The benchmark used cached preprocessing. The examples above reproduce the input workload with live preprocessing. Use the same cache settings and software revisions for throughput comparisons.

## Logs and profiling

The [2B launcher](../../best_practice/qwen3.5/sft/tune_2b.sh) writes logs to `$LOG_DIR/<tag>/train_node<RANK>.log`.
For Asys, set `ENABLE_ASYS=1` and `PROFILE_RANGE=20,20`. The launcher passes the range directly to `prof.sh` through `MODEL_PROFILE_RANGE`.
