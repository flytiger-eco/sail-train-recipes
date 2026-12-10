#!/usr/bin/env bash
# Assemble the pinned headless training workspace while inheriting SDK Torch.
set -euo pipefail
NAME=EmbodiedAI.Isaac-Velocity-Rough-G1
SRC=${SRC:-/opt/$NAME}
ROOT=${ROOT:-${WORKROOT:?Set ROOT to the mounted workspace}}
PYTHON=${PYTHON:-/usr/local/bin/python3}
mkdir -p "$ROOT/customer_scope"
for item in warp117_src customer_scope/isaaclab; do
    [[ -d "$ROOT/$item" ]] || cp -a "$SRC/$item" "$ROOT/$item"
done
[[ $(git -C "$ROOT/customer_scope/isaaclab" rev-parse HEAD) == e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4 ]]
[[ -z $(git -C "$ROOT/customer_scope/isaaclab" status --porcelain) ]]
[[ -d "$ROOT/venv" ]] || "$PYTHON" -m venv --system-site-packages "$ROOT/venv"
PY="$ROOT/venv/bin/python"
check_torch() {
    "$PY" -c 'import sys, torch; from pathlib import Path; assert sys.version_info[:2] == (3, 12); assert torch.__version__.split("+")[0] == "2.10.0"; assert Path(torch.__file__).resolve().is_relative_to(Path(sys.base_prefix).resolve()), "Torch must be inherited from the SDK"; print("Inherited Torch:", torch.__version__, torch.__file__)'
}
check_torch
retry() {
    local attempt
    for attempt in 1 2 3; do
        if "$@"; then return 0; fi
        echo "Dependency installation retry $attempt/3" >&2
        sleep 5
    done
    return 1
}
# --no-deps prevents upstream package metadata from replacing SDK Torch.
retry "$PY" -m pip install --timeout 120 --retries 5 --no-deps \
    --extra-index-url https://pypi.nvidia.com -r "$SRC/requirements/$NAME.runtime.txt"
retry "$PY" -m pip install --timeout 120 --retries 5 --no-deps \
    --index-url https://pypi.nvidia.cn -r "$SRC/requirements/$NAME.kit.txt"
check_torch
"$PY" -c 'import tensorboard'
cp "$SRC/build_warp_m890.py" "$ROOT/build_warp_m890.py"
if [[ ! -f "$ROOT/warp117_src/warp/bin/warp.so" ]]; then
    CLANG=$("$PY" -c 'from pathlib import Path; import importlib.util; print(Path(importlib.util.find_spec("warp").origin).parent / "bin/warp-clang.so")')
    cp "$CLANG" "$ROOT/warp117_src/warp/bin/warp-clang.so"
    "$PY" "$ROOT/build_warp_m890.py"
fi
LINKS=$(ldd "$ROOT/warp117_src/warp/bin/warp.so")
for library in libcudart.so.13 libnvrtc.so.13; do
    grep -Fq "/usr/local/PPU_SDK/CUDA_SDK/lib64/$library" <<< "$LINKS" \
        || { echo "FAIL: Warp dynamic linkage: $library" >&2; exit 1; }
done
cp "$SRC/train.py" "$ROOT/train.py"
echo "OK: workspace assembled at $ROOT"
