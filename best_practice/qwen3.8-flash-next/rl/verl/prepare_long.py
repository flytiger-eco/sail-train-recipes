"""Filter full-length GoLongRL bands using the exact F0 template."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def build(band, source, dest):
    low, high = {"64k": (57344, 61380), "128k": (102400, 122800), "256k": (204800, 253900)}[band]
    tokenizer = AutoTokenizer.from_pretrained(os.environ["TOKENIZER"], local_files_only=True)
    required = {"data_source", "ability", "prompt", "reward_model", "extra_info"}
    validation = set()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        for split in ("val", "train"):
            path = source / f"{split}.parquet"
            table = pq.read_table(path)
            if not required.issubset(table.column_names):
                sys.exit(f"Wrong GoLongRL schema at {path}")
            keep, sizes = [], []
            for i in range(table.num_rows):
                row = table.slice(i, 1).to_pylist()[0]
                info, reward = row["extra_info"], row["reward_model"]
                if (info.get("band") != band or reward.get("style") != "rule"
                        or reward.get("ground_truth") is None):
                    sys.exit(f"Invalid band or reward at {path} row {i}")
                prompt = row["prompt"]
                digest = hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()).digest()
                if split == "train" and digest in validation:
                    continue
                if split == "val":
                    validation.add(digest)
                text = tokenizer.apply_chat_template(
                    prompt, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
                )
                n = len(tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"])
                if low <= n <= high:
                    keep.append(i)
                    sizes.append(n)
            if not keep:
                sys.exit(f"No prompt left after applying the F0 template to {path}")
            print(band, split, "rows", len(keep), "min/mean/max", min(sizes), sum(sizes) / len(sizes), max(sizes))
            pq.write_table(table.take(keep), Path(tmp) / path.name)
        dest.mkdir(exist_ok=True)
        for split in ("val", "train"):
            name = f"{split}.parquet"
            (Path(tmp) / name).replace(dest / name)


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
