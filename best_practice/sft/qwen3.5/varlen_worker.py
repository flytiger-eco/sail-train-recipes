# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Run the training script with the Qwen varlen worker's per-rank Triton cache."""

import os
import socket
import sys
from pathlib import Path


if __name__ == "__main__":
    cache_root = os.environ.get("TRITON_CACHE_DIR")
    local_rank = os.environ.get("LOCAL_RANK")
    if cache_root and local_rank is not None:
        cache = Path(cache_root) / "qwen35_te218_paired" / socket.gethostname() / f"rank{local_rank}"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(cache)

    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
