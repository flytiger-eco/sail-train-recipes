#!/usr/bin/env bash
# BAND=32k|64k|128k|256k|all. For the full multi-node sweep use BAND=all FULL_BAND=1.
set -euo pipefail
case "${BAND:-32k}" in
    all) bands=(32k 64k 128k 256k) ;;
    32k|64k|128k|256k) bands=("${BAND:-32k}") ;;
    *) echo "BAND must be 32k, 64k, 128k, 256k or all" >&2; exit 2 ;;
esac
export DATA_DIR=${DATA_DIR:-/workspace/data}
export TOKENIZER=${HF_MODEL_PATH:-/workspace/models/Qwen3.8-Flash-Next-F0}
if [[ -z ${BANDS_ROOT:-} ]]; then
    BANDS_ROOT="$DATA_DIR/golongrl-verl-bands"
    missing=()
    for band in "${bands[@]}"; do
        if [[ ! -s "$BANDS_ROOT/band$band/train.parquet" || ! -s "$BANDS_ROOT/band$band/val.parquet" ]]; then
            missing+=("$band")
        fi
    done
    if (( ${#missing[@]} )); then
        if ! compgen -G "$DATA_DIR/GoLongRL/data/*.parquet" >/dev/null; then
            hf download Kwai-Klear/GoLongRL --repo-type dataset --local-dir "$DATA_DIR/GoLongRL"
        fi
        # Reuse the shared raw-data builder with the F0 tokenizer.
        BANDS="${missing[*]}" bash /opt/verl-ppu/build-bands.sh
    fi
fi

python3 - "$BANDS_ROOT" "${bands[@]}" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import pyarrow.parquet as pq

LIMITS = {"64k": (57344, 61380), "128k": (102400, 122800), "256k": (204800, 253900)}
REQUIRED = {"data_source", "prompt", "ability", "reward_model", "extra_info"}


def read_split(path, band):
    table = pq.read_table(path)
    if not table.num_rows or not REQUIRED.issubset(table.column_names):
        sys.exit(f"Empty or incompatible verl dataset at {path}")
    for i, row in enumerate(table.select(["reward_model", "extra_info"]).to_pylist()):
        reward, info = row["reward_model"] or {}, row["extra_info"] or {}
        if reward.get("style") != "rule" or reward.get("ground_truth") is None or info.get("band") != band:
            sys.exit(f"Invalid GoLongRL reward metadata or band at {path} row {i}")
    return table


def prompt_key(prompt):
    text = json.dumps(prompt, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).digest()


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            sha.update(block)
    return sha.hexdigest()


def select_64k_subset(train, source, seen):
    # Only the exact reference pair has stable row numbers.
    pinned = (digest(source / "train.parquet") == "a46b32f84f90c27a29bb1dc8130025357c075090130fca48a03c32013e5ab2be"
              and digest(source / "val.parquet") == "a9b846bd5b7b13f885e8d6a4ae293fb0ddffddd90987aeb9b28f4eb60cee7ab6")
    candidates = list(range(2, 39)) + [100, 134] if pinned else range(train.num_rows)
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
    print("64k selection:", "reference rows" if pinned else "by task and prompt")
    return train.take(keep)


def select_full_band(table, band, split, validation, tokenizer):
    low, high = LIMITS[band]
    keep, sizes = [], []
    for i, item in enumerate(table["prompt"]):
        prompt = item.as_py()
        if split == "train" and prompt_key(prompt) in validation:
            continue
        text = tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
        )
        n = len(tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"])
        if low <= n <= high:
            keep.append(i)
            sizes.append(n)
    if not keep:
        sys.exit(f"No prompt left after applying the F0 template to {band}/{split}")
    print(band, split, "rows", len(keep), "min/mean/max", min(sizes), sum(sizes) / len(sizes), max(sizes))
    return table.take(keep)


def prepare(band, source, dest, tokenizer):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        for split in ("val", "train"):
            name = f"{split}.parquet"
            table = read_split(source / name, band)
            # 32K keeps the original band unchanged. Exclude all source validation prompts at longer lengths.
            if band != "32k":
                if split == "val":
                    validation = {prompt_key(item.as_py()) for item in table["prompt"]}
                if tokenizer is not None:
                    table = select_full_band(table, band, split, validation, tokenizer)
                elif split == "train":
                    table = select_64k_subset(table, source, validation)
            pq.write_table(table, Path(tmp) / name)
            print(f"{dest / name}: {table.num_rows} rows")
        dest.mkdir(exist_ok=True)
        for name in ("val.parquet", "train.parquet"):
            (Path(tmp) / name).replace(dest / name)


root = Path(sys.argv[1])
ready = Path(os.environ["DATA_DIR"]) / "ready"
tokenizer = None
for band in sys.argv[2:]:
    full = band in ("128k", "256k") or (band == "64k" and os.getenv("FULL_BAND") == "1")
    if full and tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.environ["TOKENIZER"], local_files_only=True)
    prepare(band, root / f"band{band}", ready / band, tokenizer if full else None)
PY
