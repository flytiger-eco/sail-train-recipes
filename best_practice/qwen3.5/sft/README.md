# Qwen3.5-VL variable-length SFT

[All Qwen3.5 recipes](../README.md) · [Bridge image](../../../dockers/Dockerfile.Qwen35Varlen) · [Mock data generator](generate_varlen_mock.py)

The default mock run uses eight M890 cards per node, BF16, Dynamic CP and Megatron FSDP for six steps with a 32K sample limit and GA2.

| Model | Launcher | Nodes | Parallelism | MBS | Tokens per CP rank |
|---|---|---:|---|---:|---:|
| 2B | [tune_2b.sh](tune_2b.sh) | 1 | TP1 · ZeRO-2 | 12 | 8,192 |
| 4B | [tune_4b.sh](tune_4b.sh) | 1 | TP1 · ZeRO-2 | 12 | 8,192 |
| 9B | [tune_9b.sh](tune_9b.sh) | 1 | TP1 · ZeRO-2 | 12 | 8,192 |
| 27B | [tune_27b.sh](tune_27b.sh) | 2 | TP1 · ZeRO-3 | 6 | 4,096 |
| 35B-A3B | [tune_35b_a3b.sh](tune_35b_a3b.sh) | 2 | TP1 · EP4 · ZeRO-2 | 12 | 8,192 |

## Run 2B SFT

Inside the Bridge container, set the model cache and converted checkpoint paths. Generate the data once in a new or empty directory. Leave `DATA_DIR` unset to use the mock defaults.

```bash
cd best_practice/qwen3.5/sft
export HF_HOME=/models/hf-cache
export PRETRAINED_CHECKPOINT=/checkpoints/Qwen3.5-2B-fsdp-dtensor
python generate_varlen_mock.py --model-size 2b --dp 8 --output-dir /data/mock/2b-32k
bash tune_2b.sh
```

For 16K, pass `--seq-length 16384`, use `/data/mock/2b-16k` and run `SEQ_LEN=16384 bash tune_2b.sh`.
For 4B or 9B, change the model, directory, checkpoint and launcher together.

## Run on two nodes

Generate the 27B data once on shared storage using the same 192-sample batches as 2B. TP1 repacks them across 16 ranks.
Set `HF_HOME` and the checkpoint on both hosts. Replace the IP with node 0's address.

```bash
python generate_varlen_mock.py --model-size 27b --dp 8 --output-dir /data/mock/27b-32k
export PRETRAINED_CHECKPOINT=/checkpoints/Qwen3.5-27B-fsdp-dtensor
MASTER_ADDR=192.0.2.10 RANK=0 bash tune_27b.sh  # node 0
MASTER_ADDR=192.0.2.10 RANK=1 bash tune_27b.sh  # node 1
```

For 35B-A3B, use `--model-size 35b_a3b --dp 16 --output-dir /data/mock/35b_a3b-32k`, the matching checkpoint and `tune_35b_a3b.sh`.

Set `DATA_DIR` to a custom directory containing `train.jsonl` to use the real-data presets. For 27B, use `FSDP_SHARDING_STRATEGY=optim_grads` if packs may be empty or text-only. Sample caching is on by default. Set `PACK_PREPARED_CACHE=''` to disable it.
