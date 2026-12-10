#!/usr/bin/env bash
# Assemble a training workspace inside the Dockerfile.EmbodiedAI.SuperMimic-HybridRobotics container.
set -euo pipefail

SRC=${SRC:-/opt/EmbodiedAI.SuperMimic-HybridRobotics}
: "${ROOT:?Set ROOT=<workspace-root> explicitly; see this recipe README.md}"
WORK=$ROOT/ppu_work
TASK_DIR=$WORK/EmbodiedAI.SuperMimic-HybridRobotics
SCOPE=${SCOPE:-$WORK/customer_scope}
VENV=${VENV:-$ROOT/venv}
PY312=/usr/local/bin/python3

[ -d "$SRC/warp117_src" ] || { echo "FAIL: $SRC payload missing (run inside the Dockerfile.EmbodiedAI.SuperMimic-HybridRobotics image)"; exit 1; }

mkdir -p "$WORK" "$TASK_DIR" "$SCOPE"

# Copy pinned source trees and keep their worktrees clean.
[ -d "$WORK/warp117_src" ] || cp -a "$SRC/warp117_src" "$WORK/warp117_src"
for repo in mjlab_research supermimic; do
    [ -d "$SCOPE/$repo" ] || cp -a "$SRC/$repo" "$SCOPE/$repo"
    test -z "$(git -C "$SCOPE/$repo" status --porcelain)" \
        || { echo "FAIL: $repo worktree must stay clean"; exit 1; }
done

# Inherit the image SDK through the venv; use --no-deps to avoid metadata conflicts.
[ -d "$VENV" ] || "$PY312" -m venv --system-site-packages "$VENV"
pip_retry() {
    local n=0
    until "$@"; do
        n=$((n+1)); [ $n -ge 8 ] && { echo "FAIL: pip exhausted 8 attempts: $*"; return 1; }
        echo "pip retry $n: $*"; sleep 30
    done
}
# Inherit image Torch without downloading or reinstalling it; reject venv shadowing.
check_inherited_torch() {
    "$VENV/bin/python" - <<'PY'
from pathlib import Path
import subprocess
import torch
system_file = subprocess.check_output(
    ['/usr/local/bin/python3', '-c', 'import torch; print(torch.__file__)'], text=True
).strip()
assert Path(torch.__file__).resolve() == Path(system_file).resolve(), (
    'venv Torch shadows the image installation; use a new empty workspace; existing environments are not uninstalled automatically'
)
assert torch.__version__ == '2.10.0', f'Unexpected image Torch version: {torch.__version__}'
print(f'Inherited image Torch: {torch.__version__} {torch.__file__}')
PY
}
check_inherited_torch
# Install the pinned official SDK viser wheel; --no-deps prevents indirect Torch downloads.
"$PY312" "$SRC/download_wheels.py" "$ROOT/ppu_wheels" --ppu-package viser
"$VENV/bin/python" -m pip install --no-index --no-deps \
    "$ROOT/ppu_wheels/viser-1.0.26+v0.1.0.ppu2.2.0-cp312-cp312-linux_x86_64.whl"
# Use an argument array so retries do not reuse an exhausted process-substitution descriptor.
mapfile -t GENERAL_REQUIREMENTS < <(grep -v -E '^[[:space:]]*(#|$)' "$SRC/requirements/EmbodiedAI.SuperMimic-HybridRobotics.runtime.txt")
# Verify public wheels against official metadata; download with concurrent Range requests and mirror fallback.
public_install() {
    local requirement=$1
    shift
    "$VENV/bin/python" "$SRC/download_wheels.py" "$ROOT/public_wheels" \
        --requirement "$requirement" --mirror "${EMBODIEDAI_SUPERMIMIC_DOWNLOAD_MIRROR:-ustc}" \
        --workers "${EMBODIEDAI_SUPERMIMIC_DOWNLOAD_WORKERS:-8}" --install "$@"
}
# Install one package at a time; resume skips successful packages after a network timeout.
for requirement in "${GENERAL_REQUIREMENTS[@]}"; do
    echo "Installing pinned dependency: $requirement"
    pip_retry public_install "$requirement"
done

# Rebuild Warp for the SDK, then replace the upstream wheel binaries in the venv.
cp "$SRC/build_warp_m890.py" "$WORK/build_warp_m890.py"
# Use the CPU compiler from the current venv, independent of the author's directory layout.
mkdir -p "$WORK/warp117_src/warp/bin"
WARP_CLANG=$("$VENV/bin/python" -c 'import pathlib, warp; print(pathlib.Path(warp.__file__).parent / "bin/warp-clang.so")')
[ -f "$WORK/warp117_src/warp/bin/warp-clang.so" ] || cp "$WARP_CLANG" "$WORK/warp117_src/warp/bin/warp-clang.so"
if [ ! -f "$WORK/warp117_src/warp/bin/warp.so" ]; then
    (cd "$WORK" && "$VENV/bin/python" build_warp_m890.py)
fi
ldd "$WORK/warp117_src/warp/bin/warp.so" | grep -q 'PPU_SDK/CUDA_SDK/lib64/libcudart.so.13' \
    || { echo "FAIL: warp.so not dynamically linked to the PPU runtime"; exit 1; }

SITE=$("$VENV/bin/python" -c 'import warp, pathlib; print(pathlib.Path(warp.__file__).parent)')
for lib in warp.so warp-clang.so; do
    BUILT=$WORK/warp117_src/warp/bin/$lib
    [ -f "$BUILT" ] || continue
    if [ "$(sha256sum "$BUILT" | cut -d' ' -f1)" != "$(sha256sum "$SITE/bin/$lib" | cut -d' ' -f1)" ]; then
        [ -f "$SITE/bin/$lib.upstream_static.bak" ] || cp -a "$SITE/bin/$lib" "$SITE/bin/$lib.upstream_static.bak"
        cp -a "$BUILT" "$SITE/bin/$lib"
    fi
    [ "$(sha256sum "$BUILT" | cut -d' ' -f1)" = "$(sha256sum "$SITE/bin/$lib" | cut -d' ' -f1)" ] \
        || { echo "FAIL: venv $lib does not match the rebuilt binary"; exit 1; }
done

# Install the mujoco/mujoco_warp 4.0.1 overlay; prioritize mjlab research sources at runtime.
mapfile -t OVERLAY_REQUIREMENTS < <(grep -v -E '^[[:space:]]*(#|$)' "$SRC/requirements/EmbodiedAI.SuperMimic-HybridRobotics.overlays.txt")
for requirement in "${OVERLAY_REQUIREMENTS[@]}"; do
    pip_retry public_install "$requirement" --target "$TASK_DIR/overlays_mjlab"
done

# Copy only the training motion input, not development probes or historical acceptance references.
cp "$SRC/assets/stand_motion.npz" "$TASK_DIR/"
(cd "$TASK_DIR" && sha256sum -c "$SRC/assets/SHA256SUMS")

check_inherited_torch
echo "OK: workspace assembled at $ROOT"
echo "Next (host): bash best_practice/embodied_ai/EmbodiedAI.SuperMimic-HybridRobotics/train_EmbodiedAI.SuperMimic-HybridRobotics.sh"
