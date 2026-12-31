# Use Docker 26+ BuildKit's built-in Dockerfile frontend for the RUN heredocs below.
# BASE_IMAGE must contain the validated PPU stack; do not default to an older FFA build.
# Validated reference base image (SDK 2.2.2, re-measured 2026-12-14):
#   pkg.flytiger-eco.com/docker_release/vllm:0.33.0-pytorch2.13.0-ubuntu24.04-cuda13.0-py312-v2.2.2
ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS fastwam-source

ARG PYPI_INDEX_URL=https://pypi.org/simple/

ARG FASTWAM_REPO=https://github.com/yuantianyuan01/FastWAM.git
ARG FASTWAM_REF=7faa71108368fbb3b6885649f112af607427a2d4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_INDEX_URL=${PYPI_INDEX_URL} \
    FASTWAM_ROOT=/workspace/FastWAM

SHELL ["/bin/bash", "-lc"]

# The reference base image ships /opt/ffmpeg7 without an AV1 decoder ahead of the
# system libraries; drop it so TorchCodec falls back to system FFmpeg 6 (libdav1d).
# Login shells (the default CMD and `docker exec ... bash -lc`) pick this up.
RUN printf '%s\n' \
        'case ":${LD_LIBRARY_PATH}:" in' \
        '  *:/opt/ffmpeg7/lib:*)' \
        '    LD_LIBRARY_PATH="$(printf "%s" "$LD_LIBRARY_PATH" | tr ":" "\n" | grep -v "^/opt/ffmpeg7/lib$" | paste -sd: -)"' \
        '    export LD_LIBRARY_PATH ;;' \
        'esac' > /etc/profile.d/zz-fastwam-ffmpeg.sh \
    && chmod 0644 /etc/profile.d/zz-fastwam-ffmpeg.sh \
    && bash -lc 'case ":${LD_LIBRARY_PATH}:" in *:/opt/ffmpeg7/lib:*) echo "ffmpeg7 path still present" >&2; exit 1;; esac; echo "ffmpeg7 stripped from login-shell LD_LIBRARY_PATH"'

ARG APT_MIRROR=https://archive.ubuntu.com/ubuntu/
RUN sources=/etc/apt/sources.list.d/ubuntu.sources \
    && awk '/^URIs:/ { $0 = "URIs: " ENVIRON["APT_MIRROR"] } 1' "$sources" > "$sources.tmp" \
    && mv "$sources.tmp" "$sources" \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg git git-lfs libnuma1 libgl1 libglib2.0-0 \
    && apt-get clean

COPY patches/fastwam.patch /tmp/fastwam.patch
RUN git clone --filter=blob:none "${FASTWAM_REPO}" "${FASTWAM_ROOT}" \
    && git -C "${FASTWAM_ROOT}" checkout "${FASTWAM_REF}" \
    && git -C "${FASTWAM_ROOT}" apply --check /tmp/fastwam.patch \
    && git -C "${FASTWAM_ROOT}" apply /tmp/fastwam.patch \
    && bash -n "${FASTWAM_ROOT}/scripts/train_LIBERO.sh" \
    && bash -n "${FASTWAM_ROOT}/scripts/train_RoboTwin.sh" \
    && bash -n "${FASTWAM_ROOT}/scripts/train_zero1.sh"

# Validate the public baseline, patch, and syntax without training dependencies or devices.
RUN python - <<'PY'
import ast
import os
from pathlib import Path
root = Path(os.environ["FASTWAM_ROOT"])
for folder in ("src/fastwam", "scripts"):
    for path in (root / folder).rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print("FastWAM public baseline, patch, and Python/Bash syntax checks passed")
PY

FROM fastwam-source AS fastwam

ARG PYTORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu

# Do not download PPU wheels from unverified sources; validate and protect the image's stack.
# The reference base image ships torchcodec 0.15.0 (PPU build) and no DeepSpeed;
# install the official CPU TorchCodec and PPU-compatible DeepSpeed before app deps.
RUN python - <<'PY'
import importlib.metadata as metadata
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import torch
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__ == "2.13.0", torch.__version__
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-input",
                       "--index-url", os.environ["PYTORCH_CPU_INDEX_URL"],
                       "torchcodec==0.17.0+cpu"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-input",
                       "deepspeed==0.18.7"])
protected = ("torch", "torchvision", "triton", "torchcodec", "deepspeed")
versions = {name: metadata.version(name) for name in protected}
assert versions["torchcodec"] == "0.17.0+cpu", versions
assert versions["deepspeed"] == "0.18.7", versions
constraints = Path("/tmp/fastwam-ppu.constraints.txt")
constraints.write_text("".join(f"{name}=={version}\n" for name, version in versions.items()))
root = Path(os.environ["FASTWAM_ROOT"])
spec = tomllib.loads((root / "pyproject.toml").read_text())
requirements = [value for value in spec["project"]["dependencies"]
                if value.split("==", 1)[0] not in protected]
requirements += ["ftfy==6.3.1", "scipy==1.15.3", "scikit-learn==1.6.1", "chardet==5.2.0", "joblib==1.6.0"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-input", "-c", str(constraints), *requirements])
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(root)])
assert versions == {name: metadata.version(name) for name in protected}, "PPU stack versions changed during installation"
PY

# No devices are required during build; validate eight GPUs, video decoding, and NUMA permissions at runtime.
RUN python -c "import torch, torchvision, triton, deepspeed, accelerate, torchcodec, fastwam.runtime; from torchcodec.decoders import VideoDecoder; assert accelerate.__version__ == '1.12.0'; assert deepspeed.__version__ == '0.18.7'; assert torchcodec.__version__ == '0.17.0+cpu'; print('FastWAM dependency imports and PPU stack checks passed')"

WORKDIR /workspace/FastWAM
CMD ["/bin/bash"]
