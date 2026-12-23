#!/usr/bin/env bash
# Use the existing GoLongRL band builder or read a mounted five-column dataset.
set -euo pipefail
band=${BAND:-32k}
case "$band" in 32k|64k|128k|256k) ;; *) echo "BAND must be 32k, 64k, 128k or 256k" >&2; exit 2 ;; esac
export DATA_DIR=${DATA_DIR:-/workspace/data}
export TOKENIZER=${HF_MODEL_PATH:-/workspace/models/Qwen3.8-Flash-Next-F0}
if [[ -z "${BANDS_ROOT:-}" ]]; then
    BANDS_ROOT="$DATA_DIR/golongrl-verl-bands"
    if [[ ! -s "$BANDS_ROOT/band$band/train.parquet" || ! -s "$BANDS_ROOT/band$band/val.parquet" ]]; then
        if ! compgen -G "$DATA_DIR/GoLongRL/data/*.parquet" >/dev/null; then
            hf download Kwai-Klear/GoLongRL --repo-type dataset --local-dir "$DATA_DIR/GoLongRL"
        fi
        # Share the Qwen3.5 recipe's band boundaries and verl schema, using this model's tokenizer.
        BANDS="$band" bash /opt/verl-ppu/build-bands.sh
    fi
fi
if [[ $band == 128k || $band == 256k || ( $band == 64k && ${FULL_BAND:-0} == 1 ) ]]; then
    exec python3 "$(dirname "$0")/prepare_long.py" "$band" "$BANDS_ROOT/band$band" "$DATA_DIR/ready/$band"
fi
python3 - "$band" "$BANDS_ROOT/band$band" "$DATA_DIR/ready/$band" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import pyarrow.parquet as pq

band, source, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
tables = {}
required = {"data_source", "prompt", "ability", "reward_model", "extra_info"}
for split in ("train", "val"):
    path = source / f"{split}.parquet"
    table = pq.read_table(path)
    if not table.num_rows or not required.issubset(table.column_names):
        sys.exit(f"Empty or incompatible verl dataset at {path}")
    for row in table.select(["reward_model", "extra_info"]).to_pylist():
        reward, info = row["reward_model"], row["extra_info"]
        if reward.get("style") != "rule" or reward.get("ground_truth") is None or info.get("band") != band:
            sys.exit(f"Invalid GoLongRL reward metadata or band at {path}")
    tables[split] = table

if band == "64k":
    # Only the exact reference pair has stable row numbers. Otherwise select by task and prompt.
    def digest(split):
        with (source / f"{split}.parquet").open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
            return digest.hexdigest()

    pinned = (digest("train") == "a46b32f84f90c27a29bb1dc8130025357c075090130fca48a03c32013e5ab2be"
              and digest("val") == "a9b846bd5b7b13f885e8d6a4ae293fb0ddffddd90987aeb9b28f4eb60cee7ab6")
    train = tables["train"]
    candidates = list(range(2, 39)) + [100, 134] if pinned else range(train.num_rows)
    def prompt_key(prompt):
        return json.dumps(prompt, ensure_ascii=False, sort_keys=True)
    seen = {prompt_key(p) for p in tables["val"]["prompt"].to_pylist()}
    keep = []
    for i in candidates:
        mode = train["extra_info"][i].as_py().get("reward_mode") or ""
        if train["data_source"][i].as_py() != "longbench_pro" or not mode.startswith("T5.1 "):
            continue
        key = prompt_key(train["prompt"][i].as_py())
        if key not in seen:
            seen.add(key)
            keep.append(i)
    if not keep or (pinned and len(keep) != 39):
        sys.exit("Expected non-overlapping LongBench Pro T5.1 prompts for 64k")
    tables["train"] = train.take(keep)
    print("64k selection:", "reference rows" if pinned else "by task and prompt")

dest.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    for name, table in tables.items():
        pq.write_table(table, Path(tmp) / f"{name}.parquet")
    dest.mkdir(exist_ok=True)
    for name, table in tables.items():
        path = dest / f"{name}.parquet"
        (Path(tmp) / path.name).replace(path)
        print(f"{path}: {table.num_rows} rows")
PY
