[← Qwen3.5-VL](../../../../docs/qwen3.5/README.md) · [Configuration](tuning.md) · [Variable-length training](../../../../best_practice/sft/qwen3.5/README.md)

# Fixed-length profiling

Inside the [MCore container](setup.md#open-the-container), set `HF_MODEL` to the 2B tokenizer folder.
Run each command separately from the `benchmark/mcore/qwen3.5` directory. Use `PROFILE=off` when measuring throughput.

## Capture one step

```bash
PROFILE=torch PROFILE_STEPS=5-5 TAG_SUFFIX=_torch NUM_IMAGES=0 bash tune_2b.sh
```

```bash
PROFILE=asys PROFILE_STEPS=5-5 TAG_SUFFIX=_asys NUM_IMAGES=0 bash tune_2b.sh
```

`PROFILE_STEPS` starts at 1 and includes both endpoints. Asys capture must finish within `CUDA_GRAPH_WARMUP_STEPS` (default 5). The suffix keeps the two runs in separate directories.

## Find the output

Paths are relative to `$OUTPUT_DIR/<tag>/` with the default profile settings.

| Output | Path |
|---|---|
| Training log | `train_node<rank>.log` |
| Command and environment | `meta/cmd.txt`, `meta/run.env` |
| Torch trace for rank 0 | `profile/rank-0.json.gz` |
| Asys report | `profile/capture_node<rank>.asysrep` |
