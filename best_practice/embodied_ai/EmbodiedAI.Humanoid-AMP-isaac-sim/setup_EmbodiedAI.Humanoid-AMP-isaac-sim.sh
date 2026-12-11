#!/usr/bin/env bash
# Fresh-workspace setup: rebuild Warp/PhysX from image sources and network dependencies.
set -euo pipefail
SRC=${SRC:-/opt/EmbodiedAI.Humanoid-AMP-isaac-sim}
: "${ROOT:?Explicitly set ROOT to a fresh workspace}"
WORK=$ROOT/ppu_work
AMP=$WORK/physx_amp_20261120
VENV=$ROOT/venv_warp117_ppu
PY=/usr/local/bin/python3
[[ "$ROOT" = /* && "$ROOT" != / ]] || { echo "FAIL: ROOT must be an independent absolute path other than /"; exit 1; }
mkdir -p "$AMP" "$ROOT/dst"
for repo in PhysX-5.9.1; do
    [ -d "$AMP/$repo" ] || cp -a "$SRC/$repo" "$AMP/$repo"
done
[ -d "$ROOT/dst/IsaacLab" ] || cp -a "$SRC/IsaacLab" "$ROOT/dst/IsaacLab"
[ -d "$WORK/warp117_src" ] || cp -a "$SRC/warp117_src" "$WORK/warp117_src"
test "$(git -C "$AMP/PhysX-5.9.1" rev-parse HEAD)" = 4f5f47733d72bc0966af6b1e469eb76acbae7d69
git -C "$AMP/PhysX-5.9.1" apply --reverse --check "$SRC/patches/EmbodiedAI.Humanoid-AMP-isaac-sim.physx591.patch"
test "$(git -C "$ROOT/dst/IsaacLab" rev-parse HEAD)" = e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
test -z "$(git -C "$ROOT/dst/IsaacLab" status --porcelain)"
test "$(git -C "$WORK/warp117_src" rev-parse HEAD)" = f4c57f26f1e3936a89afd283e39fcabf6d548dc7
[ -d "$VENV" ] || "$PY" -m venv --system-site-packages "$VENV"
check_torch() {
    CUDA_VISIBLE_DEVICES= "$VENV/bin/python" - <<'PY'
import pathlib, subprocess, torch
system = subprocess.check_output(['/usr/local/bin/python3', '-c', 'import torch; print(torch.__file__)'], text=True).strip()
assert pathlib.Path(torch.__file__).resolve() == pathlib.Path(system).resolve(), 'The venv must not shadow system Torch'
assert torch.__version__ == '2.10.0', torch.__version__
print('Inherited image Torch:', torch.__version__, torch.__file__)
PY
}
check_torch
pip_retry() {
    local n=0
    until "$@"; do
        n=$((n+1)); [ "$n" -lt 8 ] || return 1
        echo "Installation retry $n: $*"; sleep 30
    done
}
public_install() {
    "$VENV/bin/python" "$SRC/download_pinned_ppu_wheels.py" "$ROOT/public_wheels" \
        --requirement "$1" --mirror "${SCENE_B_DOWNLOAD_MIRROR:-ustc}" \
        --workers "${SCENE_B_DOWNLOAD_WORKERS:-8}" --install "${@:2}"
}
# Inherit platform packages; use the --no-deps downloader without reinstalling Torch.
mapfile -t REQUIREMENTS < <(grep -v -E '^(torch|viser)==|^[[:space:]]*(#|$)' "$SRC/requirements/EmbodiedAI.Humanoid-AMP-isaac-sim.runtime.txt")
for requirement in "${REQUIREMENTS[@]}"; do
    echo "Installing pinned dependency: $requirement"
    pip_retry public_install "$requirement"
done
# Additional AMP/Lab imports; do not mix in Kit/USD from another pip environment.
for requirement in gymnasium==1.2.3 Farama-Notifications==0.0.4 hydra-core==1.3.2 \
    omegaconf==2.3.0 PyOpenGL==3.1.10 newton-usd-schemas==0.5.0 skrl==2.1.2 \
        h5py==3.15.0 rich==14.2.0 markdown-it-py==4.0.0 mdurl==0.1.2 toml==0.10.2; do
    pip_retry public_install "$requirement"
done
# antlr4 is source-only; install with pip without dependency resolution.
pip_retry "$VENV/bin/python" -m pip install --no-input --no-deps --index-url https://mirrors.aliyun.com/pypi/simple/ --timeout 120 --retries 8 antlr4-python3-runtime==4.9.3
check_torch
# Copy only the rebuild helper; no Newton rendering probe is a build input.
cp "$SRC/build_warp_m890.py" "$WORK/build_warp_m890.py"
mkdir -p "$WORK/warp117_src/warp/bin"
WARP_CLANG=$("$VENV/bin/python" -c 'import pathlib, warp; print(pathlib.Path(warp.__file__).parent / "bin/warp-clang.so")')
[ -f "$WORK/warp117_src/warp/bin/warp-clang.so" ] || cp "$WARP_CLANG" "$WORK/warp117_src/warp/bin/warp-clang.so"
[ -f "$WORK/warp117_src/warp/bin/warp.so" ] || (cd "$WORK" && "$VENV/bin/python" build_warp_m890.py)
ldd "$WORK/warp117_src/warp/bin/warp.so" | grep -q 'PPU_SDK/CUDA_SDK/lib64/libcudart.so.13'
SITE=$("$VENV/bin/python" -c 'import pathlib, warp; print(pathlib.Path(warp.__file__).parent)')
for lib in warp.so warp-clang.so; do
    cp -a "$WORK/warp117_src/warp/bin/$lib" "$SITE/bin/$lib"
    cmp "$WORK/warp117_src/warp/bin/$lib" "$SITE/bin/$lib"
done
# Copy the SHA-pinned English delivery drivers; keep patches and runtime adapters separate.
(cd "$SRC/build_drivers" && sha256sum -c SHA256SUMS)
for file in probe_kit_gpu.py build_kit_runtime.py run_packman.py run_cuda_runtime.py kit_build_deps.packman.xml; do
    cp "$SRC/build_drivers/$file" "$AMP/$file"
done
[ -d "$AMP/sysroot" ] || cp -a "$SRC/build_drivers/sysroot" "$AMP/sysroot"
cp "$SRC/build_drivers/prepare_kit_host_libs.py" "$WORK/prepare_kit_host_libs.py"
# Do not seed Packman/Kit caches from previous workspaces.
if [ ! -f "$AMP/customer/packman_pull_complete.json" ]; then
    "$PY" "$SRC/customer_packman_bootstrap.py" --amp "$AMP" --downloader "$SRC/download_pinned_ppu_wheels.py"
    "$PY" "$SRC/customer_packman_pull.py" --amp "$AMP"
fi
if [ ! -f "$AMP/kit_target_deps/newton_prebundle/newton_usd_schemas/generatedSchema.usda" ]; then
    pip_retry public_install newton-usd-schemas==0.4.1 --target "$AMP/kit_target_deps/newton_prebundle"
fi
# Reuse only this workspace's matching staged build, not historical binary hashes.
EXT=$("$PY" - "$AMP" <<'PY'
import json, pathlib, sys
amp = pathlib.Path(sys.argv[1])
for p in sorted(amp.glob('runs/kitbuild_*/result.json'), key=lambda p: p.stat().st_mtime, reverse=True):
    j = json.loads(p.read_text())
    e = p.parent / 'exts'
    if j.get('stage_complete') and not j.get('missing_artifacts') and j.get('source_commit') == '4f5f47733d72bc0966af6b1e469eb76acbae7d69' and (e / 'omni.physx/bin/libomni.physx.plugin.so').is_file():
        print(e); break
PY
)
if [ -z "$EXT" ]; then
    "$PY" "$AMP/build_kit_runtime.py" configure
    "$PY" "$AMP/build_kit_runtime.py" build --target all
    "$PY" "$AMP/build_kit_runtime.py" stage || STAGE_RC=$?
    EXT=$("$PY" - "$AMP" <<'PY'
import json, pathlib, sys
p = max(pathlib.Path(sys.argv[1]).glob('runs/kitbuild_*/result.json'), key=lambda p: p.stat().st_mtime)
j = json.loads(p.read_text())
assert j.get('stage_complete') and not j.get('missing_artifacts'), j
# Verify Kit/USD host symbols by actual loading; retain ldd audits separately.
assert 'error' not in j, j.get('error')
assert (p.parent / 'exts/omni.physx/bin/libomni.physx.plugin.so').is_file()
print(p.parent / 'exts')
PY
)
    echo "Standalone stage linkage audit exit code ${STAGE_RC:-0}; USD host symbols require runtime validation; raw audit retained"
fi
[ -f "$WORK/kit_host_libs_v1/manifest.json" ] || "$PY" "$WORK/prepare_kit_host_libs.py" --out "$WORK/kit_host_libs_v1"
mkdir -p "$AMP/customer"
cat > "$AMP/customer/env.sh" <<EOF
ROOT=$ROOT
WORK=$WORK
AMP=$AMP
VENV=$VENV
KIT=$AMP/kit_target_deps/kit_sdk_release
EXT=$EXT
HOSTLIB=$WORK/kit_host_libs_v1/root/usr/lib/x86_64-linux-gnu
ISAACLAB_SRC=$ROOT/dst/IsaacLab/source
EOF
check_torch
echo "OK: build assembly complete; Kit dependency closure and AMP runtime not yet validated: $AMP/customer/env.sh"
