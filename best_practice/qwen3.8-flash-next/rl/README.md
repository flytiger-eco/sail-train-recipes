# GoLongRL on Qwen3.8-Flash-Next

Train F0 with online GRPO using [verl 0.10.0](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh), VeOmni and BF16 vLLM 0.34.0. Each step samples eight responses per prompt, applies rule-based rewards, updates the actor with R3 router replay and synchronizes weights to one TP8 replica per eight cards. `BATCH` sets both the prompt batch and PPO mini-batch.

## Choose the patches

| Patch | Build option | Effect |
|---|---|---|
| [01 Support](../../../dockers/patches/qwen38-golongrl-01-support.patch) | Always on | Reward dispatch, TileLang QSA compatibility, vLLM sleep and R3 index copies |
| [02 Memory](../../../dockers/patches/qwen38-golongrl-02-memory.patch) | `WITH_MEMORY=1` | SwapAdamW, lazy moments, resident dense optimizer state and optional CPU lookup for frozen PLE |
| [03 QSA](../../../dockers/patches/qwen38-golongrl-03-qsa.patch) | `WITH_QSA=1` | Triton selected sparse GQA forward and backward for eligible inputs, otherwise TileLang |
| [04 Operators](../../../dockers/patches/qwen38-golongrl-04-operators.patch) | `WITH_OPERATORS=1` | Grouped RMSNorm, gated residual fusion and topology-aware CPU binding |

- **02** requires 1 TiB free on a local SSD per host and at least 1,800,000,000 KiB available RAM on M890P or 1,350,000,000 KiB on 810E. Set `SSD` to a writable local directory. At optimizer initialization, each host must still have 1,650 GiB available for an 8-card job or 1,100 GiB for larger jobs, subject to the container memory limit.
- **`PLE_CPU`** controls frozen actor lookups only. It requires 02 on M890P and defaults to 1 on a single M890P node with 02 and 0 elsewhere. vLLM performs lookups on the device.
- **`BIND_CPU`** with 04 works on both platforms. `auto` binds workers when the topology matches, `1` requires a match and `0` disables binding. All builds use native EP8 communication.

## Build the image

Run **one** [Dockerfile](../../../dockers/Dockerfile.Qwen38VerlGoLongRL) build from the repository root with access to the PPU registry, PPU package index, GitHub source archives and Python package mirror. Use the same image on all hosts. For a custom build, omit any optional flags from the second command and use a fresh tag.

```bash
# 01 only
export IMAGE=golongrl-verl:0.10.0-support
DOCKER_BUILDKIT=1 docker build -f dockers/Dockerfile.Qwen38VerlGoLongRL -t "$IMAGE" .
```
```bash
# 01–04
export IMAGE=golongrl-verl:0.10.0-full
DOCKER_BUILDKIT=1 docker build -f dockers/Dockerfile.Qwen38VerlGoLongRL -t "$IMAGE" \
  --build-arg WITH_MEMORY=1 --build-arg WITH_QSA=1 --build-arg WITH_OPERATORS=1 .
```

Choose one setup in a clean Bash session per host. Export `IMAGE` with the tag built above, then continue to [Prepare and launch](#prepare-and-launch).

## Run on one node

```bash
export BOARD=m890p NNODES=1 BAND=32k BATCH=2 STEPS=3
```

For 810E, set `BOARD=810e`. Single-node 64K requires `BAND=64k BATCH=2`.

## Multi-node M890P profiles

The two-node runs used 16 cards, FSDP2, EP8, PLE8, full gradient checkpointing and asynchronous activation offload. Each node ran one BF16 TP8 replica with prefix caching and chunked prefill (2,048 tokens per batch).

| Band | Prompt / response cap | SP / DP | Actor baseline | Actor optimized | Rollout | Max seqs/replica | KV GiB/card |
|---|---:|---:|---:|---:|---|---:|---:|
| `32k` | 28,600 / 4,096 | 4 / 4 | 8,192 | 14,336 | `standard` | 16 | 3 |
| `64k` | 61,380 / 4,096 | 4 / 4 | 16,384 | 16,384 | `wide` | 16 | 14 |
| `128k` | 122,800 / 8,192 | 8 / 2 | 16,384 | 16,384 | `wide` | 12 | 24 |
| `256k` | 253,900 / 8,192 | 8 / 2 | 32,768 | 32,768 | `wide` | 8 | 28 |

Both builds use the same vLLM concurrency and KV cache limits at each length. Actor budgets are tokens per card per microbatch. The launcher defaults to `standard`. The example selects `M890_ROLLOUT=wide` at 64K–256K for both builds.

Use a shared `$WORK` directory on a trusted network and a fresh `RUN_ID` common to both hosts. The launcher waits up to five minutes for peers.

```bash
export BOARD=m890p NNODES=2 BAND=32k BATCH=16 STEPS=3
export NODE_RANK=0  # Set to 1 on the worker
export MASTER_ADDR=192.0.2.10 FABRIC=eth0  # Rank 0 IPv4 address and local network interface
export MASTER_PORT=24970 RUN_ID=golongrl-001  # Reserve 9 consecutive ports from MASTER_PORT
unset M890_SP M890_ACTOR_TOKENS
export PLE_CPU=0 M890_ROLLOUT=standard
if [[ $BAND != 32k ]]; then export M890_ROLLOUT=wide; fi
```

**Optimized 32K only.** Run `export M890_ACTOR_TOKENS=14336` on both hosts after the block above. SP4 is the default. Leave this override unset for the baseline and for all other bands.

**Frozen PLE during vLLM sleep.** The multi-node M890P launcher enables `sleep_preserve_parameter_names=["*.ngram_embedding.*"]` for all four bands with the full build. vLLM backs up the frozen F0 tables to host RAM during sleep and restores them on wake. Allow about 95 GiB per TP8 replica. This is independent of actor `PLE_CPU`. Single-node and partial builds omit the override.

## Prepare and launch

On each host, set `MODEL` to a complete F0 Hugging Face export including the tokenizer and chat template. Mount external symlink targets at their original paths. Use different workspaces for single-node and multi-node 64K data.

```bash
export WORK=/path/to/golongrl MODEL=/path/to/Qwen3.8-Flash-Next-F0
# With 02, also set SSD=/path/on/local/ssd/golongrl
model=(-v "$MODEL:/workspace/models/Qwen3.8-Flash-Next-F0:ro")
```

Run once per band on one host. [Check weights](verl/prepare_weights.sh) validates the shards listed in the weight index (131 for the reference export). [Prepare data](verl/prepare_data.sh) downloads [GoLongRL](https://huggingface.co/datasets/Kwai-Klear/GoLongRL) if needed and writes `data/ready/$BAND/`. The full 64K band supplies enough prompts for three 16-prompt updates.

```bash
umask 077
mkdir -p "$WORK/data" "$WORK/output"
full=0
if (( NNODES > 1 )); then full=1; fi
docker run --rm --cpus 8 -e BAND -e FULL_BAND="$full" "${model[@]}" \
  -v "$WORK/data:/workspace/data" --entrypoint /bin/bash "$IMAGE" \
  -ec 'bash prepare_weights.sh && bash prepare_data.sh'
```

On **each** reserved, idle host, check the patch flags, `ppo_max_token_len_per_gpu`, `max_num_seqs` and `kv_cache_memory_bytes` in the [train.sh](verl/train.sh) preview.

```bash
opts=(-e BOARD -e NNODES -e BAND -e BATCH -e STEPS -e PLE_CPU -e BIND_CPU)
net=()
if (( NNODES > 1 )); then
  opts+=(-e NODE_RANK -e MASTER_ADDR -e MASTER_PORT -e RUN_ID -e M890_ROLLOUT
         -e M890_SP -e M890_ACTOR_TOKENS -e GLOO_SOCKET_IFNAME="$FABRIC" -e NCCL_SOCKET_IFNAME="$FABRIC")
  net=(--network host)
fi
preview=$(docker run --rm --network none "${opts[@]}" --entrypoint /bin/bash "$IMAGE" train.sh --dry-run) || exit 1
printf '%s\n' "$preview"
```

Launch in the same shell on each host, starting with rank 0.

```bash
scratch=()
if [[ $preview == *" MEMORY=1 "* ]]; then
  mkdir -p "${SSD:?Set SSD for patch 02}"
  scratch=(-v "$SSD:/swap")
fi
cards=8
if [[ $BOARD == 810e ]]; then cards=16; fi
devices=(--device=/dev/alixpu --device=/dev/alixpu_ctl --device=/dev/alixpu_sep --device=/dev/infiniband)
for ((i=0; i<cards; i++)); do devices+=("--device=/dev/alixpu_ppu$i"); done
docker run --rm --init --shm-size=128g --ulimit memlock=-1 --cap-add IPC_LOCK \
  "${net[@]}" "${opts[@]}" "${devices[@]}" "${model[@]}" "${scratch[@]}" \
  -v "$WORK/data:/workspace/data:ro" -v "$WORK/output:/workspace/output" \
  --entrypoint /bin/bash "$IMAGE" train.sh
```

Check `trainer.log` under `$WORK/output/golongrl-*/` or `$WORK/output/$RUN_ID/node-*/` for finite losses, nonzero gradients and weight sync after each update. Check that all `finished` files contain zero on multi-node runs. A non-finite gradient can skip an optimizer update even when the process exits successfully. Evaluation, checkpoint saves and resume are disabled.

## Performance Results

### Two nodes × 8 M890P

Both configurations used 16 prompts × 8 responses and two BF16 TP8 replicas. The baseline used 01 and the optimized runs used all four patches. Times are in seconds.

| Band | Configuration | Rollout | Actor | Sync | Step | Tokens/s/card | Peak GiB/card |
|---|---|---:|---:|---:|---:|---:|---:|
| 32K | Baseline | 468.84 | 544.02 | 24.16 | 1,037.18 | 210.79 | 117.43 |
| 32K | Optimized | 480.42 | 393.19 | 23.81 | **897.59** | 243.55 | 100.35 |
| 64K | Baseline | 415.37 | 1,030.88 | 24.08 | 1,470.49 | 332.84 | 126.50 |
| 64K | Optimized | 416.63 | 877.24 | 23.92 | 1,317.98 | 371.38 | 103.14 |
| 128K | Baseline | 486.90 | 2,695.47 | 30.74 | 3,213.30 | 281.96 | 126.67 |
| 128K | Optimized | 490.01 | 1,985.56 | 24.81 | 2,500.56 | 362.25 | 111.69 |
| 256K (cold start) | Baseline | 853.55 | 5,558.07 | 32.47 | 6,455.24 | 288.05 | 143.71 |
| 256K (cold start) | Optimized | 880.18 | 5,135.43 | 25.04 | 6,051.90 | 307.16 | 119.78 |

Times and throughput at 32K–128K exclude warm-up. At 256K, both runs include startup because the optimized run reached its time limit after one complete update. Peak memory covers completed updates, including warm-up.

The optimized 64K and 256K runs retained frozen PLE weights during vLLM sleep. The 32K and 128K results predate retention. We excluded the 128K rerun because a non-finite gradient caused the optimizer to skip an update.

### 32K optimized configuration

| SP / DP | Actor tokens/card | Rollout (s) | Actor (s) | Sync (s) | Step (s) | Tokens/s/card | Peak GiB/card |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 / 4 | 8,192 | 484.64 | 471.31 | 175.28 | 1,131.40 | 193.18 | 93.94 |
| 2 / 8 | 16,384 | 457.34 | 493.88 | 139.76 | 1,091.13 | 200.24 | 101.81 |
| 4 / 4 | 14,336 | 480.42 | 393.19 | 23.81 | **897.59** | 243.55 | 100.35 |
| 4 / 4 | 16,384 | 569.73 | 389.09 | 23.70 | 982.68 | 222.33 | 100.24 |

In a separate SP4 test at 8,192 tokens/card, CPU PLE saved 4.91 GiB/card on average and increased actor time by 11.6%.

### Operator accuracy on M890P

| Candidate | Reference | Max relative L2 | Forward + backward (ms) |
|---|---|---:|---:|
| SwapAdamW | Fused AdamW, 25 parameter comparisons | 0% | — |
| Triton QSA | TileLang, 48 captured selections | 0.04675% | 102.27 → 60.06¹ |
| Grouped RMSNorm | PyTorch, 8,192 tokens | 0.005404% | 8.968 → 0.558 |
| Gated residual | Eager BF16, 8,192 tokens | 0.00000133% | 2.901 → 0.380 |

¹ QSA timing uses synthetic BF16 inputs with 8,192 query and 16,384 KV tokens. Two small cases against dense FP32 reached 0.32% relative L2. The preview shows `QSA=1` for builds with `WITH_QSA=1`. Triton requires eligible BF16 shapes, unique valid indices per query, local Q ≤ 32,768 and global KV ≤ 65,536. SP8 gathers K/V before attention. The 128K and 256K runs exceeded the KV limit and used **TileLang QSA**. All four optimized bands produced a TileLang compiler warning about concurrent writes to `logprobs`. Its numerical impact remains unverified.

### One node × 16 ZW810E

These runs used an earlier optimization bundle. Checkpoint saving was interrupted at 64K.

| Band | Batch | Rollout (s) | Actor (s) | Sync (s) | Step (s) | Tokens/s/card |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 16 | 1,137.261 | 966.316 | 592.005 | 2,696.030 | 81.31 |
| 64K | 2 | 503.923 | 355.857 | 397.084 | 1,257.067 | 49.75 |
