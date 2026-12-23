#!/usr/bin/env bash
# Check the Hugging Face export in place. No conversion or writes to shared weights.
set -euo pipefail
model=${HF_MODEL_PATH:-/workspace/models/Qwen3.8-Flash-Next-F0}
if [[ ! -f "$model/model.safetensors.index.json" && -n "${MODEL_REPO:-}" ]]; then
    hf download "$MODEL_REPO" --local-dir "$model"
fi

python3 - "$model" <<'PY'
import json
from collections import defaultdict
from pathlib import Path
import struct
import sys

model = Path(sys.argv[1])
for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
    if not (model / name).is_file():
        sys.exit(f"Missing {model / name}. Set HF_MODEL_PATH to a complete F0 export.")
if not (model / "chat_template.jinja").is_file() and not json.loads(
    (model / "tokenizer_config.json").read_text()
).get("chat_template"):
    sys.exit("A chat template is required for online rollout.")

index = json.loads((model / "model.safetensors.index.json").read_text())
shards = defaultdict(set)
for key, name in index["weight_map"].items():
    if Path(name).name != name or not name.endswith(".safetensors"):
        sys.exit(f"Invalid shard path {name}")
    shards[name].add(key)
if not shards:
    sys.exit("Empty weight map")

total = 0
for name, keys in sorted(shards.items()):
    path = model / name
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if not 0 < length < 100_000_000:
            sys.exit(f"Invalid safetensors header in {name}")
        tensors = json.loads(f.read(length))
    tensors.pop("__metadata__", None)
    if set(tensors) != keys:
        sys.exit(f"Index disagrees with {name}")
    offset = 0
    for start, end in sorted(t["data_offsets"] for t in tensors.values()):
        if start != offset or end < start:
            sys.exit(f"Invalid tensor offsets in {name}")
        offset = end
    if path.stat().st_size != 8 + length + offset:
        sys.exit(f"Incorrect file size for {name}")
    total += offset
if index.get("metadata", {}).get("total_size", total) != total:
    sys.exit("Tensor byte count disagrees with the weight index")
print(f"Checked {len(shards)} shards and {total:,} tensor bytes at {model}")
PY
