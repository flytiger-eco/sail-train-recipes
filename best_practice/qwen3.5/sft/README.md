# Qwen3.5-VL variable-length SFT

[All Qwen3.5 recipes](../README.md) · [Bridge image](../../../dockers/Dockerfile.Qwen35Varlen) · [Mock data generator](generate_varlen_mock.py)

The launchers use BF16, Dynamic CP and Megatron FSDP on eight M890 cards per node. The default sequence length is 8,192 tokens.

| Model | Launcher | Nodes | Parallelism | MBS × GA | Tokens per CP rank |
|---|---|---:|---|---|---:|
| 2B | [tune_2b.sh](tune_2b.sh) | 1 | TP1 · ZeRO-2 | 12 × 8 | 16,384 |
| 4B | [tune_4b.sh](tune_4b.sh) | 1 | TP1 · ZeRO-2 | 12 × 8 | 12,288 |
| 9B | [tune_9b.sh](tune_9b.sh) | 1 | TP1 · ZeRO-2 | 12 × 8 | 10,240 |
| 27B | [tune_27b.sh](tune_27b.sh) | 2 | TP1 · ZeRO-3 | 6 × 2 | 4,096 |
| 35B-A3B | [tune_35b_a3b.sh](tune_35b_a3b.sh) | 2 | TP1 · EP4 · ZeRO-2 | 12 × 8 | 10,240 |

## Run 2B SFT

Inside the Bridge container, set the paths to your Hugging Face cache, dataset and converted FSDP checkpoint.
`DATA_DIR` must contain `train.jsonl` with typed conversations and images accessible inside the container.

```bash
cd best_practice/qwen3.5/sft
export HF_HOME=/models/hf-cache
export DATA_DIR=/data/llava-next/json
export PRETRAINED_CHECKPOINT=/checkpoints/Qwen3.5-2B-fsdp-dtensor
PRINT_COMMAND_ONLY=1 bash tune_2b.sh
bash tune_2b.sh
```

Find the command and training log in `$LOG_DIR/<tag>/`. Set `PACK_PREPARED_CACHE=''` to disable sample caching.

## Run on two nodes

Set `HF_HOME` and `DATA_DIR` as above on both hosts. Replace the example IP with node 0's address and run the line for each node.

```bash
export PRETRAINED_CHECKPOINT=/checkpoints/Qwen3.5-27B-fsdp-dtensor
MASTER_ADDR=192.0.2.10 RANK=0 bash tune_27b.sh  # node 0
MASTER_ADDR=192.0.2.10 RANK=1 bash tune_27b.sh  # node 1
```

For 27B, ZeRO-3 requires an image in every pack. If empty or text-only packs are possible, set `FSDP_SHARDING_STRATEGY=optim_grads` on both nodes to use TP2 and ZeRO-2.
