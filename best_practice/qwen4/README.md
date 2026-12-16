# Qwen4

| Model | Entry | Layout |
|---|---|---|
| Qwen4-35B-A3B | [tune_35b_a3b.sh](tune_35b_a3b.sh) | 1 × 8 MegaMoE or 2 × 8 DeepEP |
| Qwen3.8-Next-Flash proxy | [tune_qwen38_next_flash_proxy_1n8gpu.sh](tune_qwen38_next_flash_proxy_1n8gpu.sh) | 1 × 8 |
| Qwen3.8-Next-Flash 125B-A6B | [tune_qwen38_next_flash_full_64gpu.sh](tune_qwen38_next_flash_full_64gpu.sh) | 8 × 8 |

All three launchers default to `QSA_BACKEND=triton`.
Follow the [Flash guide](Qwen3.8-next-flash.md) for their separate image, MCore
revision and options. Only the 35B entry supports the dry runs below.

## Qwen4-35B-A3B

**Experimental.** The default single-node run can fail in DDP backward with
TE `5781f991` and MCore `f899f7e8`. See [#45](https://github.com/flytiger-eco/sail-train-recipes/issues/45)
for compatibility work. Check the [environment requirements](#environment)
before launching on M890.

| File under `internal/` | Responsibility |
|---|---|
| [qwen_model_template.sh](internal/qwen_model_template.sh) | Block pattern, GDN, QSA, mHC, experts and Engram |
| [parallel_template.sh](internal/parallel_template.sh) | Process layout, DP, global batch and torchrun rendezvous |
| [training_template.sh](internal/training_template.sh) | Data, tokenizer, optimizer schedule and logging |
| [upstream_optimizations.sh](internal/upstream_optimizations.sh) | Distributed optimizer, gradient overlap and MoE fusions |
| [sail_optimizations.sh](internal/sail_optimizations.sh) | PPU runtime and backend selection |
| [ppu_env.sh](internal/ppu_env.sh) | Shared checkout checks and Flash backend settings |
| [common.sh](internal/common.sh) | Argument assembly and launch |

The default BF16 preset uses eight accelerators on one node. The 80-block pattern
contains 30 GDN, 10 QSA and 40 expert blocks. Each expert block routes to 8 of 256
experts. The recipe uses 4 mHC streams, CPU-offloaded Engram tables, EP8, TP1,
PP1, CP1, MBS1, GBS512, 64 microbatches per update, 4096 tokens and no MTP.

### Environment

Use a Qwen4 MCore checkout that includes the [Triton backend and tile-index fix](https://github.com/flytiger-eco/Megatron-LM-for-sail/pull/104).
The launchers pass `MCORE_QSA_SPARSE_BACKEND=triton` for this backend.
Use a matching [Transformer Engine build](https://github.com/flytiger-eco/TransformerEngine-for-sail/commit/5781f991ea2bc7087d94e7adf915bc3f8bfcf1b5)
with BF16 MegaMoE, grouped GEMM and peer access. Build TE against the runtime
PyTorch installation. Install Triton, Flash Linear Attention 0.5.2 and the
communication libraries for the chosen backend. DeepEP is required for its
comparison path. Reserve enough host memory for the frozen Engram tables.

### Launch

Run from this directory inside the training container. Inspect the printed
command before launching. The dry run requires only Bash.

~~~bash
export MEGATRON_LM_PATH=/workspace/Megatron-LM-for-sail
TUNE_DRY_RUN=1 bash tune_35b_a3b.sh
ITERS=5 bash tune_35b_a3b.sh
~~~

For two nodes, run one copy per host with the same `MASTER_ADDR` and
`MASTER_PORT` (default 29500). Set `NODE_RANK` to 0 or 1. The two-node
preset uses EP16 and GA32. Both presets use TP1, PP1 and CP1.

~~~bash
NNODES=2 NODE_RANK=1 MASTER_ADDR=rank0.example.org TUNE_DRY_RUN=1 bash tune_35b_a3b.sh
~~~

For 8K on two nodes, the 16-device DeepEP preset (EP16, TP1, PP1, CP1)
recomputes the first 12 blocks and sets the QSA indexer loss chunk to 1024.
On a shared ICN fabric, run the following on both nodes with the appropriate rank.

~~~bash
NNODES=2 NODE_RANK=1 MASTER_ADDR=rank0.example.org SEQ_LEN=8192 \
    DEEPEP_NUM_MAX_ICN_PEERS=16 DEEP_EP_WARMUP_ENABLED=1 bash tune_35b_a3b.sh
~~~

Override `TP`, `PP`, `CP`, `EP`, `MBS`, `GA`, `SEQ_LEN` or `TRAIN_ITERS` as needed.
DP = NNODES × NPROC_PER_NODE / (TP × PP × CP), and GBS = MBS × GA × DP.
`TRAIN_ITERS` takes precedence over `ITERS` and defaults to 5.
Logs go to `$OUTPUT_DIR/<layout>/train_node<rank>.log` under the launch
directory (default `./qwen4_runs`). Set a different output directory per run.

The default benchmark uses mock data, a null tokenizer and forced load balancing.
The following example uses a preprocessed dataset prefix and a compatible local
tokenizer. It disables forced load balancing. Use absolute paths because the launcher
changes to the MCore checkout.
This short launch does not save checkpoints. **CPU offload freezes the Engram
tables even with real data.** To train them, set `ENGRAM_LOOKUP=trainable`
and budget additional accelerator memory.

~~~bash
BENCH_MODE=0 DATA_PATH=/data/train TOKENIZER_MODEL=/models/tokenizer \
    bash tune_35b_a3b.sh
~~~

### Backend selection

| Variable | Default | Scope |
|---|---|---|
| MOE_BACKEND | megamoe | TE owns dispatch and combine. Two nodes default to deepep for flex with 36 SMs. |
| CE_IMPL | tiled | Fused TP1 tiled cross entropy. Use native for comparison. |
| QSA_BACKEND | triton | Block-sparse attention with the layout indexer loss. |
| ENGRAM_LOOKUP | host | device and pinned require the extended offload lookup interface. trainable disables offload. |
| FUSE_WGRAD | 0 | Requires the [TE gradient API](https://github.com/flytiger-eco/TransformerEngine-for-sail/pull/112) and its MCore adapter with eager DDP. Direct FP32 accumulation changes rounding. |
| GDN_SPLIT_GEMM | 0 | Requires the optional TE Linear splitting interface and MCore GDN adapter. |

The default command uses the base interfaces. After applying the corresponding
integration changes and rebuilding TE, inspect the candidate and baseline separately.

~~~bash
ENGRAM_LOOKUP=pinned FUSE_WGRAD=1 GDN_SPLIT_GEMM=1 \
    TUNE_DRY_RUN=1 bash tune_35b_a3b.sh
MOE_BACKEND=deepep CE_IMPL=native TUNE_DRY_RUN=1 bash tune_35b_a3b.sh
~~~

### Validation status

Command construction is tested in the recipe repository. Short benchmark runs
used an additional `--no-gradient-accumulation-fusion` flag. Record the image
digest, installed TE wheel hash and MCore revision with each result. Compare
losses, indexer loss, gradient norm and peak allocated memory before timing.
Use the median of steps 3–5 for a short single-node performance comparison.
