"""Enable Liger RMS normalization on the M890 policy and rollout workers."""
from __future__ import annotations

import inspect
import logging
import os
import sys
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_INSTALLED = False
_EAGER_FORWARD = None


def enable_ppu_elementwise_opt() -> str:
    """Opt into the PPU widened-cast kernels (bf16 -> fp32).

    ``PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT`` selects the dedicated
    ``ppu_opt_elementwise_kernels/nocast_elementwise`` path in libtorch_cuda.
    Measured A/B (``_a15_eleopt_probe.py``): 2048x4096 bf16->fp32 111.9us ->
    27.9us (4.0x), 720x1152 14.8us -> 4.2us (3.5x); narrowing casts, mul and add
    are untouched. The flag is read at kernel-dispatch time, so setting it AFTER
    ``import torch`` still takes effect (verified: 112us -> 27.3us), which is why
    it can be injected from this hook instead of the launch script.

    ``setdefault`` keeps an explicit operator override (e.g. "...=0") authoritative.
    """
    os.environ.setdefault("PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT", "1")
    return os.environ["PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT"]


def _import_liger_rmsnorm():
    """Load LigerRMSNormFunction without touching site-packages.

    This venv's liger wheel (0.8.5+v0.1.0.ppu2.2.1) is packaged incompletely:
    ``liger_kernel/ops/__init__.py`` imports an ``experimental`` subpackage that
    is not on disk, so any ``liger_kernel.ops.*`` import raises
    ModuleNotFoundError. Pre-register a bare ``liger_kernel.ops`` package (with a
    real ``__path__``) to bypass that ``__init__``, then load ``rms_norm.py`` by
    file location. Only in-process ``sys.modules`` state is touched.
    """
    import importlib.util
    import types

    import liger_kernel

    ops_dir = Path(liger_kernel.__file__).parent / "ops"
    if "liger_kernel.ops" not in sys.modules:
        pkg = types.ModuleType("liger_kernel.ops")
        pkg.__path__ = [str(ops_dir)]
        sys.modules["liger_kernel.ops"] = pkg
    import liger_kernel.ops.utils  # noqa: F401  (real submodule used by rms_norm)

    spec = importlib.util.spec_from_file_location(
        "liger_kernel.ops.rms_norm", str(ops_dir / "rms_norm.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["liger_kernel.ops.rms_norm"] = mod
    spec.loader.exec_module(mod)
    return mod.LigerRMSNormFunction


def _make_fused_forward(liger_fn, eager_forward):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Fused Triton path is device-only and inference-only: anything else
        # (CPU meta/init passes, integer debug tensors, or a graph that will be
        # backwarded) keeps the official eager formula. See the module docstring
        # for the measured 39-CU backward regression that motivates the grad gate.
        if (
            not hidden_states.is_cuda
            or not hidden_states.is_floating_point()
            or (torch.is_grad_enabled() and hidden_states.requires_grad)
        ):
            return eager_forward(self, hidden_states)
        return liger_fn(
            hidden_states,
            self.weight,
            self.variance_epsilon,
            0.0,
            "llama",
            False,
        )

    return forward


def apply_liger_rmsnorm() -> bool:
    """Idempotently rebind Qwen3VLTextRMSNorm.forward to the fused kernel.

    Returns True on first install, False if already installed or skipped. The
    eager body is fingerprinted first: if a future transformers revision changes
    the formula, we leave it alone rather than silently alter numerics.
    """
    global _INSTALLED, _EAGER_FORWARD
    if _INSTALLED:
        return False

    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

    eager = Qwen3VLTextRMSNorm.forward
    try:
        src = inspect.getsource(eager)
    except (OSError, TypeError):  # pragma: no cover - source unavailable
        src = ""
    if "pow(2).mean(-1" not in src or "torch.rsqrt" not in src:
        logger.warning(
            "[A15SDE][liger-rmsnorm] Qwen3VLTextRMSNorm.forward does not match the"
            " expected eager RMSNorm body; leaving it unpatched."
        )
        return False

    liger_fn = _import_liger_rmsnorm().apply
    _EAGER_FORWARD = eager
    Qwen3VLTextRMSNorm.forward = _make_fused_forward(liger_fn, eager)
    _INSTALLED = True
    logger.info(
        "[A15SDE][liger-rmsnorm] Qwen3VLTextRMSNorm.forward rebound to"
        " LigerRMSNormFunction (casting_mode=llama, in_place=False); covers the"
        " language tower AND the diffusion expert (same class)."
    )
    return True


def install() -> bool:
    """Entry point for the gated hook: env opt-in + fused RMSNorm."""
    value = enable_ppu_elementwise_opt()
    ok = apply_liger_rmsnorm()
    logger.info(
        "[A15SDE][liger-rmsnorm] PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=%s fused=%s",
        value,
        ok,
    )
    return ok
