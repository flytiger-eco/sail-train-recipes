#!/usr/bin/env bash
#
# Install pinned zero-patch Qwen3.6-35B-A3B SFT dependencies inside a running
# sdk2.2.1-2.11.0-ubuntu24.04-cuda13.0-py312 base container.
#
# Usage (inside container):
#   bash install_deps.sh
#
# Environment (all overridable):
#   PIP_INDEX_URL        PyPI index URL for PPU wheels
#   MEGATRON_CORE_WHEEL  Direct URL to the CE megatron_core 0.19.2 wheel
set -euo pipefail

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple}"
MEGATRON_CORE_WHEEL="${MEGATRON_CORE_WHEEL:-https://pkg.flytiger-eco.com/artifactory/pypi_generic/megatron_core/0.19.2+v0.1.0.ppu2.2.1/megatron_core-0.19.2+cu130torch2.11.0ubuntu2404ce-cp312-cp312-linux_x86_64.whl}"

# Base image ships setuptools==75.8.0 with packaging==21.3; upgrade packaging
# first so PPU sdist metadata generation succeeds.
python3 -m pip install -U "packaging>=24.2"

# Install the CE megatron_core wheel directly (0.19.2 sdist metadata defaults
# to OE) before mcore_bridge resolves megatron_core.
python3 -m pip install "${MEGATRON_CORE_WHEEL}"

python3 -m pip install \
  "huggingface_hub==1.33.0" \
  "transformers==5.14.1" \
  "flash_linear_attention==0.4.1+v0.1.0.ppu2.2.0" \
  "fla_core==0.4.1+v0.1.0.ppu2.2.0"

# Re-pin transformers==5.14.1 alongside ms_swift so dependency resolution does
# not drift to an incompatible transformers release.
python3 -m pip install \
  "ms_swift==4.5.0" \
  "mcore_bridge==1.6.2" \
  "transformers==5.14.1"

# Install both flash_attn_3==3.0.0 (native FA3 for head_dim=256 in TE 2.16.1,
# zero TE patch) and flash_attn==2.8.2 (checked during frozen multimodal ViT
# loading). TE 2.16.1 uses in-place BF16 CrossEntropy (~134 GiB peak).
python3 -m pip install \
  "transformer_engine==2.16.1+v0.1.0.ppu2.2.1" \
  "deep_ep==2.2.0+v0.1.0.ppu2.2.0" \
  "flash_attn_3==3.0.0+v0.2.0.ppu2.2.0" \
  "flash_attn==2.8.2+v0.2.0.ppu2.2.0"

# Keep NumPy 2.x ABI compatibility with scipy / scikit-learn.
python3 -m pip install \
  "qwen_vl_utils==0.0.14" \
  "tensorboard==2.22.0" \
  "numpy==2.5.5" \
  "pyarrow==26.0.1" \
  "scipy>=1.14" \
  "scikit-learn>=1.5"

apt-get update
apt-get install -y --no-install-recommends numactl
python3 -m pip check || true
