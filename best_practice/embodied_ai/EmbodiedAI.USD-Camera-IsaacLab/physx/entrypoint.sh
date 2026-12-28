#!/usr/bin/env bash
# The staged image contains absolute Kit paths rooted at /stage.
set -euo pipefail
umask 077
[[ ${OMNI_KIT_ACCEPT_EULA:-} == yes ]] || { echo 'Kit license acceptance required' >&2; exit 1; }
visible=$(ppu-smi --query-ppu=uuid --format=csv,noheader)
[[ -n "$visible" && "$visible" == "$UUID" ]] || { echo 'Unexpected device' >&2; exit 1; }
export ROOT=/stage/build
configs=("$ROOT"/ppu_work/physx_amp_*/customer/env.sh)
[[ ${#configs[@]} == 1 && -f "${configs[0]}" ]] ||
    { echo 'Expected one staged PhysX Kit configuration' >&2; exit 1; }
export PHYSX_ROOT="${configs[0]%/customer/env.sh}"
set -a
source "${configs[0]}"
set +a
export PROBE_OUT=/tmp/capture
mkdir "$PROBE_OUT"
cd "$PROBE_OUT"
for pair in HOME:home XDG_CACHE_HOME:cache XDG_CONFIG_HOME:config XDG_DATA_HOME:data TMPDIR:tmp; do
    mkdir "${pair#*:}"
    export "${pair%:*}=$PROBE_OUT/${pair#*:}"
done
export OMNI_KIT_ALLOW_ROOT=1 ISAACSIM_ASSET_ROOT=/data/assets CARB_APP_PATH="$KIT"
export LD_LIBRARY_PATH="$KIT:$HOSTLIB:/usr/local/PPU_SDK/CUDA_SDK/lib64" PYTHONFAULTHANDLER=1
unset PYTHONPATH ISAAC_PATH PYTHONOPTIMIZE
printf '[package]\ntitle = "USD camera"\nversion = "0.1.0"\n[dependencies]\n"omni.kit.loop" = {}\n' >probe.kit
/usr/local/bin/python3 -u /camera/kit_camera.py
/usr/local/bin/python3 -u /camera/verify.py "$PROBE_OUT"
