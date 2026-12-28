#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
A=${ISAAC_WORKROOT:?Set ISAAC_WORKROOT to the prepared IsaacLab workspace}
deps=${USD_DEPS:?Set USD_DEPS to the CPython 3.12 directory containing pxr and usd_core.libs}
uuid=$(bash device.sh 32)
card=$GPU
out=$(mktemp -d "$PWD/test.XXXXXX")
echo "$out $card"
mkdir -p cache
docker run --rm --network none --shm-size 4g --device=/dev/alixpu --device=/dev/alixpu_ctl --device=/dev/alixpu_ppu"$card" -v "$A:$A:ro" -v "$PWD:/task:ro" -v "$out:/out" -v "$PWD/cache:/cache" -v "$deps:/deps:ro" -e PXR_AR_DEFAULT_SEARCH_PATH="$A/venv/lib/python3.12/site-packages/isaacsim/kit/mdl/core/Base" -e HOME=/tmp -e CUDA_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e A="$A" -e UUID="$uuid" -e OPENBLAS_NUM_THREADS=4 -e CAMERA_BLOCK_DIM="${CAMERA_BLOCK_DIM:-}" -e WARP_CACHE_PATH=/cache --entrypoint bash "${IMAGE:?Set IMAGE to the matching IsaacLab image}" -c 'set -e; test "$UUID" = "$(ppu-smi --query-ppu=uuid --format=csv,noheader)"; cd /out; "$A"/venv/bin/python -u /task/live.py' 2>&1 |tee "$out/log"
