#!/usr/bin/env bash
# SDK/GPU/PVD/Warp build stage invoked by setup_runtime.py.
set -euo pipefail
: "${SOURCE_ROOT:?Set the fresh image source directory}"
: "${BUILD_ROOT:?Set a new empty build directory}"
: "${PY310:?Set a Python 3.10 interpreter with NumPy installed}"
SDK=/usr/local/PPU_SDK/CUDA_SDK
J=${J:-16}
[[ "$J" =~ ^[1-9][0-9]*$ ]] || { echo 'FAIL: J must be positive'; exit 2; }
[[ "$BUILD_ROOT" = /* && ! -e "$BUILD_ROOT" && "$BUILD_ROOT" != *[[:space:]]* ]] \
  || { echo 'FAIL: Use a new absolute BUILD_ROOT without whitespace'; exit 2; }
"$PY310" -B -c 'import sys, numpy; assert sys.version_info[:2] == (3, 10)'
[[ -x "$SDK/bin/nvcc" ]] || { echo 'FAIL: PPU nvcc is required'; exit 2; }
mkdir "$BUILD_ROOT"
cp -a "$SOURCE_ROOT/PhysX" "$BUILD_ROOT/PhysX"
cp -a "$SOURCE_ROOT/warp" "$BUILD_ROOT/warp"
P="$BUILD_ROOT/PhysX"
[[ $(git -C "$P" rev-parse HEAD) = 09ff24f3279b735e672ff27b155cbf49f6296f4d ]]
[[ $(git -C "$BUILD_ROOT/warp" rev-parse HEAD) = 75544dfa34d46262e05900c13fa66d91f35e63dd ]]
CM=( -DPHYSX_ROOT_DIR="$P/physx" -DTARGET_BUILD_PLATFORM=linux
    -DCMAKE_MODULE_PATH="$P/physx/source/compiler/cmake/modules"
    -DPUBLIC_RELEASE=1 -DCMAKE_BUILD_TYPE=Release
    -DPX_GENERATE_STATIC_LIBRARIES=ON -DPX_OUTPUT_LIB_DIR="$BUILD_ROOT/out/lib"
    -DPX_OUTPUT_BIN_DIR="$BUILD_ROOT/out/bin" )
export CPATH="/usr/include${CPATH:+:$CPATH}"
cmake -S "$P/physx/source/compiler/cmake" -B "$BUILD_ROOT/sdk_static" "${CM[@]}" \
  -DPX_GENERATE_GPU_PROJECTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="$SDK/bin/nvcc"
cmake --build "$BUILD_ROOT/sdk_static" -j "$J"
cmake -S "$P/physx/source/compiler/cmakegpu" -B "$BUILD_ROOT/sdk_gpu" "${CM[@]}" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="$SDK/bin/nvcc"
cmake --build "$BUILD_ROOT/sdk_gpu" -j "$J"
cmake -S "$P/physx/pvdruntime/compiler/cmake" -B "$BUILD_ROOT/pvd" "${CM[@]}"
cmake --build "$BUILD_ROOT/pvd" -j "$J"
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
(cd "$BUILD_ROOT/warp" && "$PY310" -B "$HERE/build_warp.py")
readelf -d "$BUILD_ROOT/warp/warp/bin/warp.so" | grep 'NEEDED.*libcudart.so.13'
readelf -S "$BUILD_ROOT/warp/warp/bin/warp.so" | grep 'hggc_fatbin'
echo 'SOURCE_BUILD_COMPLETE: SDK/GPU/PVD/Warp; setup continues with omni and staging'
