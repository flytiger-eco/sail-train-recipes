# Qwen3.5-35B-A3B RL

[All Qwen3.5 recipes](../README.md) · [GoLongRL setup and results](../../../docs/qwen3.5/golongrl.md)

Choose one framework for 32K–256K GRPO on eight M890 cards. Follow its guide to build the image, prepare weights and data, and launch training.

| Guide | Weights | Data | Training |
|---|---|---|---|
| [slime](../../../docs/qwen3.5/golongrl.md#golongrl-long-context-grpo-slime-040-rl) | [Convert to torch_dist](slime/prepare_weights.sh) | [Prepare JSONL](slime/prepare_data.sh) | [slime/train.sh](slime/train.sh) |
| [verl](../../../docs/qwen3.5/golongrl.md#golongrl-long-context-rl-with-verl-091-8x-m890) | [Check Hugging Face weights](verl/prepare_weights.sh) | [Prepare Parquet](verl/prepare_data.sh) | [verl/train.sh](verl/train.sh) |
