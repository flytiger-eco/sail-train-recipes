# Build with --build-arg MEGATRON_LM_DEV_SHA=<dev HEAD> to verify the revision and refresh the clone.
ARG GIT_PROXY=""
ARG GIT_SSL_VERIFY="true"

ARG BASE_IMAGE=pkg.flytiger-eco.com/docker_release/llm:sdk2.2.1-pytorch2.13.0-ubuntu24.04-cuda13.0-py312-20261116
FROM ${BASE_IMAGE}

ARG GIT_PROXY
ARG GIT_SSL_VERIFY
ARG MEGATRON_BRIDGE_COMMIT=7bd66ba0001d39f04523c7317d61d342ff9dddd0
ARG MEGATRON_LM_BRANCH=dev
ARG MEGATRON_LM_DEV_SHA

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple \
    PIP_EXTRA_INDEX_URL=https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

WORKDIR /workspace

# Ignore the base image's Git redirection without changing global Git configuration.
RUN GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
    git -c http.proxy="$GIT_PROXY" -c http.sslVerify="$GIT_SSL_VERIFY" \
        clone https://github.com/NVIDIA-NeMo/Megatron-Bridge.git /workspace/Megatron-Bridge

WORKDIR /workspace/Megatron-Bridge

COPY patches/qwen35_varlen.patch /tmp/qwen35_varlen.patch
COPY patches/qwen35-varlen-dcp-fsdp-bridge.patch /tmp/qwen35-dcp-bridge.patch
COPY patches/qwen35-varlen-native-bridge.patch /tmp/qwen35-native-bridge.patch

RUN git checkout "$MEGATRON_BRIDGE_COMMIT" \
    && git apply --check /tmp/qwen35_varlen.patch \
    && git apply /tmp/qwen35_varlen.patch \
    && git apply --check /tmp/qwen35-dcp-bridge.patch \
    && git apply /tmp/qwen35-dcp-bridge.patch \
    && git apply --check /tmp/qwen35-native-bridge.patch \
    && git apply /tmp/qwen35-native-bridge.patch \
    && GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
        git -c http.proxy="$GIT_PROXY" -c http.sslVerify="$GIT_SSL_VERIFY" \
        clone --depth 1 --single-branch --branch "$MEGATRON_LM_BRANCH" \
        https://github.com/flytiger-eco/Megatron-LM-for-sail.git 3rdparty/Megatron-LM \
    && { test -z "$MEGATRON_LM_DEV_SHA" || test "$(git -C 3rdparty/Megatron-LM rev-parse HEAD)" = "$MEGATRON_LM_DEV_SHA"; } \
    && git -C 3rdparty/Megatron-LM rev-parse HEAD \
    && test -f 3rdparty/Megatron-LM/megatron/core/__init__.py

# Select the 2.21.0 distribution built for this base image's PPU SDK.
RUN echo 'transformer_engine==2.21.0+v0.1.0.ppu2.2.1' > /tmp/te-sdk-constraint.txt \
    && PIP_EXTRA_INDEX_URL= python -m pip install -c /tmp/te-sdk-constraint.txt --no-build-isolation transformer_engine==2.21.0 \
        -i https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

# Keep the remaining PPU stack from the base image.
# Megatron-LM and Megatron-Bridge are installed with --no-deps so pip cannot
# replace the PPU torch/TransformerEngine/flash-attn wheels. Python-level
# dependencies are installed explicitly below, pinned to the versions in the
# Megatron-Bridge uv.lock where they matter.
RUN python -c "import torch; print('base torch', torch.__version__)" \
    && python -c "import torch; v=torch.__version__.split('+')[0]; open('/tmp/ppu-constraints.txt','w').write(f'torch=={v}\nnumpy<2\n')"

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -c /tmp/ppu-constraints.txt \
        "transformers==5.20.1" \
        "datasets==5.1.0" \
        "pyarrow==25.0.1" \
        "megatron-energon==7.4.1" \
        "peft==0.21.0" \
        "diffusers==0.38.0" \
        "huggingface_hub>=1.0" \
        "qwen-vl-utils==0.0.14" \
        modelscope \
        nvidia-modelopt==0.42.0 \
        nvidia-resiliency-ext==0.7.0 \
        einops accelerate omegaconf "hydra-core>=1.3.4,<1.4" \
        "tensorboard>=2.19.0" rich \
        six "regex>=2024.11.6" pyyaml "tqdm>=4.67.1" \
        typing-extensions fsspec pybind11

RUN python -m pip install --no-deps --no-build-isolation \
        flash_attn_3==3.0.0+v1.0.0.ppu2.2.1 \
        -i https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

RUN python -m pip install --no-deps --no-build-isolation -c /tmp/ppu-constraints.txt \
        flash_linear_attention==0.4.1+v0.1.0.ppu2.2.0 \
        fla-core==0.4.1+v0.1.0.ppu2.2.0 \
        -i https://pkg.flytiger-eco.com/artifactory/api/pypi/pypi_index/simple

RUN python -m pip install -e ./3rdparty/Megatron-LM --no-deps \
    && python -m pip install -e . --no-deps --no-build-isolation

ARG CAUSAL_CONV1D_COMMIT=cd81f0413cad2fc1e6f17e785ac39f59aae690cd

# Force the PPU toolchain build instead of downloading NVIDIA prebuilt wheels.
RUN GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
    git -c http.proxy="$GIT_PROXY" -c http.sslVerify="$GIT_SSL_VERIFY" \
        clone https://github.com/Dao-AILab/causal-conv1d.git /workspace/causal-conv1d \
    && git -C /workspace/causal-conv1d checkout "$CAUSAL_CONV1D_COMMIT" \
    && CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=4 \
        python -m pip install --no-build-isolation --no-deps /workspace/causal-conv1d \
    && python -c "import causal_conv1d; from causal_conv1d import causal_conv1d_fn; from causal_conv1d.cpp_functions import causal_conv1d_bwd_function; print('causal-conv1d', causal_conv1d.__version__, 'imports ok')"

# Import check: avoid importing megatron.bridge.recipes here because the
# diffusion recipes pull diffusers/xformers and require a visible accelerator
# at import time. The full import is verified after the container starts.
RUN python -c "import megatron.core, megatron.bridge, modelopt, transformers, datasets, peft; import megatron.bridge.training.checkpointing; from nvidia_resiliency_ext.inprocess import CallWrapper; print('imports ok')"

# Use container-native source paths without mounting experimental host sources.
ENV MEGATRON_CORE_ROOT="" \
    MEGATRON_BRIDGE_ROOT="" \
    PYTHONPATH=/workspace/Megatron-Bridge:/workspace/Megatron-Bridge/src:/workspace/Megatron-Bridge/3rdparty/Megatron-LM
# Auditing requires pytest; do not resolve or replace the base torch/TE/FA3 stack.
RUN python -m pip install --no-deps pytest==7.2.0 \
    && python -c "from megatron.core.datasets.data_schedule import build_sequence_packing_plan; from megatron.core.distributed import DistributedDataParallelConfig; from megatron.bridge.data.packing.global_batch import CachedPackingSample; assert hasattr(DistributedDataParallelConfig, 'megatron_fsdp_ordered_grad_reduce'); print('DCP/FSDP interface checks passed')"

CMD ["/bin/bash"]
