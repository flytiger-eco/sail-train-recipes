# Qwen3.5 tuned text benchmarks

Use [tune_text.sh](../../best_practice/qwen3.5/benchmark/tune_text.sh) for a fixed
20-step BF16 mock text run. The [8K](benchmarks.md) and [long-context](long-context.md)
launchers retain their original defaults, including EP16 for 35B-A3B.

## Measured TFLOP/s per card

| Model | Cards | 8K · CP1 | 16K · CP2 | 32K · CP4 |
|---|---:|---:|---:|---:|
| 2B | 8 | 234.63 | 199.66 | 188.37 |
| 4B | 8 | 240.11* | 208.84 | 198.52 |
| 9B | 8 | 267.42 | 247.56 | 238.22 |
| 27B | 16 | 239.34 | 221.81 | 214.77 |
| 35B-A3B | 16 | 145.02 | 135.42 | 135.68 |

The [CSV](tuned-text.csv) gives batch sizes, parallelism and median step times
for each selected run and its control. Each cell uses the fastest valid run
by median time over steps 12–20. Throughput divides model FLOPs per card by
that median, excluding recomputation. Runs completed all 20 steps with finite
loss and gradient norms and no skipped steps. Small numerical differences
remain. These short runs do not establish convergence or gradient equivalence.

Controls use the same global batch and sequence length with MBS1, GA8,
EP16 for MoE and the original launcher optimizations. Compare against
`baseline_ms` from this campaign, since historical runs used different hosts.
For 2B at 8K, two runs reached 56.54% MFU at a 415 TFLOP/s peak.
For 35B-A3B at 16K, EP8 with fused cross entropy reduced median step time
from 11,505.4 to 10,625.5 ms (7.65%). This measures the combined change.
Treat differences below 1% (9B 8K and 27B 8K/16K) as inconclusive.
27B 8K also trails the earlier 241.9 TFLOP/s result.

\* The fastest 4B 8K run used a different host and driver from the control.
On the control host, MBS2 reached 56.98% MFU versus 54.89% for MBS1.

## Run a preset

Follow the [container setup](setup.md). Use a clean shell with the model
tokenizer available locally. Choose `MODEL_VARIANT` from `2b`, `4b`, `9b`,
`27b`, `35b_a3b` and `SEQ_LEN` from `8192`, `16384`, `32768`.

```bash
cd best_practice/qwen3.5/benchmark
TUNE_DRY_RUN=1 MODEL_VARIANT=2b SEQ_LEN=8192 bash tune_text.sh
HF_MODEL=/models/Qwen3.5-2B MODEL_VARIANT=2b SEQ_LEN=8192 bash tune_text.sh
```

For 27B and 35B-A3B run on both nodes with the same reachable master address
and port. Set RANK to 0 on the master and 1 on the other node.

```bash
export MASTER_ADDR="${MASTER_ADDR:?set the master address}" MASTER_PORT=29500
export RANK="${RANK:?set the node rank}"
HF_MODEL=/models/Qwen3.5-35B-A3B MODEL_VARIANT=35b_a3b SEQ_LEN=16384 bash tune_text.sh
```

### Configuration

- 8K uses attention graphs for 2B, 4B and 9B. 2B uses MBS4/GA2 and 4B
  uses MBS2/GA4. All other rows use MBS1/GA8. GDN output normalization
  and gating are fused for all 8K rows except 4B.
- 16K and 32K use chunkwise GDN CP and FLA cross entropy except for
  27B 32K, which uses the original loss and all-gather. 4B 16K and
  9B 32K use all-to-all. Other CP rows use point-to-point communication.
- 27B uses Megatron-FSDP with TP1 and 32 recomputed layers at 8K, and
  TP2 at 16K/32K. 35B-A3B uses EP8, DeepEP and forced balance with
  expert communication overlap enabled only at 8K.

### Measurement environment

Eight 144 GiB M890P cards per node, drivers 2.2.1 or 2.4.0, image
`qwen4-engram:eu9512`, Recipes `6337e35` and Megatron-LM-for-sail
`2ef1b84ec`. The wrapper reproduces the archived recipe arguments.
Hosts used NUMA-local affinity (16 physical cores per rank with SMT),
`PCCL_MNNVL_ENABLE=1` and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Configure affinity
and network interfaces for your cluster. Profiling, checkpoint writes
and MTP were disabled.
