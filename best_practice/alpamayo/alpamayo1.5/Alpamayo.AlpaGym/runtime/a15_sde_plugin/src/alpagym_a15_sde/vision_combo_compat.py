"""Use a batched vision attention path for equal-length segments with a fallback for other inputs."""
from __future__ import annotations

import atexit
import inspect
import logging
import os
import sys
from contextvars import ContextVar
from functools import wraps

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_INSTALLED = False
_EAGER_FORWARD = None
COUNTS = {"combo_calls": 0, "fallback_calls": 0,
          "layout_checks": 0, "layout_reuses": 0}
# 仅在一次视觉模型调用内复用；不跨批缓存 tensor 地址或相机布局。
_LAYOUT_SCOPE = ContextVar("a15_vision_layout_scope", default=None)


def _layout_version(cu_seqlens):
    try:
        return cu_seqlens._version
    except RuntimeError:
        # inference tensor 不带 version counter；HF 的块循环不修改 cu_seqlens。
        return None


def _equal_layout(cu_seqlens, seq_length):
    scope = _LAYOUT_SCOPE.get()
    version = _layout_version(cu_seqlens) if scope is not None else None
    if scope is not None:
        previous = scope.get("layout")
        if (previous is not None and previous[0] is cu_seqlens
                and previous[1:3] == (version, seq_length)):
            COUNTS["layout_reuses"] += 1
            return previous[3]
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    COUNTS["layout_checks"] += 1
    layout = None
    if lengths.numel() and bool((lengths == lengths[0]).all()):
        n, seg = lengths.numel(), int(lengths[0])
        if seg > 0 and n * seg == seq_length:
            layout = (n, seg)
    if scope is not None:
        scope["layout"] = (cu_seqlens, version, seq_length, layout)
    return layout


def _make_layout_scope(eager_forward):
    @wraps(eager_forward)
    def forward(self, *args, **kwargs):
        if (self.training or torch.compiler.is_compiling() or torch.jit.is_tracing()
                or torch.jit.is_scripting()):
            return eager_forward(self, *args, **kwargs)
        token = _LAYOUT_SCOPE.set({})
        try:
            return eager_forward(self, *args, **kwargs)
        finally:
            _LAYOUT_SCOPE.reset(token)
    return forward


def _install_layout_scope(vision_cls):
    eager = vision_cls.forward
    if getattr(eager, "__a15_layout_scope__", False):
        return
    src = inspect.getsource(eager)
    markers = ("for layer_num, blk in enumerate(self.blocks)",
               "cu_seqlens=cu_seqlens", "position_embeddings=position_embeddings")
    if any(marker not in src for marker in markers):
        raise RuntimeError("视觉布局复用的 HF 块循环指纹不匹配")
    wrapped = _make_layout_scope(eager)
    wrapped.__a15_layout_scope__ = True
    vision_cls.forward = wrapped


def _make_combo_forward(tr, eager_forward):
    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None,
                position_embeddings=None, **kwargs):
        if (
            not hidden_states.is_cuda
            or not hidden_states.is_floating_point()
            or self.training
            or self.config._attn_implementation != "sdpa"
            or position_embeddings is None
            or kwargs
            or (torch.is_grad_enabled() and hidden_states.requires_grad)
        ):
            COUNTS["fallback_calls"] += 1
            return eager_forward(self, hidden_states, cu_seqlens,
                                 rotary_pos_emb=rotary_pos_emb,
                                 position_embeddings=position_embeddings, **kwargs)
        seq_length = hidden_states.shape[0]
        if _LAYOUT_SCOPE.get() is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            equal = bool((lengths == lengths[0]).all())
            layout = (lengths.numel(), int(lengths[0])) if equal else None
        else:
            layout = _equal_layout(cu_seqlens, seq_length)
        if layout is None:
            COUNTS["fallback_calls"] += 1
            return eager_forward(self, hidden_states, cu_seqlens,
                                 rotary_pos_emb=rotary_pos_emb,
                                 position_embeddings=position_embeddings, **kwargs)
        n, seg = layout
        heads, head_dim = self.num_heads, self.head_dim
        q, k, v = (
            self.qkv(hidden_states).reshape(seq_length, 3, heads, -1)
            .permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        q, k = tr.fused_apply_rotary_pos_emb_vision(q, k, cos, sin)
        if not (q.is_contiguous() and k.is_contiguous()):
            # triton RoPE declined this shape (its _supported gate fell back to
            # HF, whose output layout is not the contiguous (S,H,D) the
            # zero-copy view requires) -> keep the whole call eager.
            COUNTS["fallback_calls"] += 1
            return eager_forward(self, hidden_states, cu_seqlens,
                                 rotary_pos_emb=rotary_pos_emb,
                                 position_embeddings=position_embeddings, **kwargs)

        def vw(t):  # (S,H,D) contiguous -> (N,H,L,D) zero-copy
            return t.view(n, seg, heads, head_dim).permute(0, 2, 1, 3)

        vc = v.reshape(n, seg, heads, head_dim).transpose(1, 2).contiguous()
        o = F.scaled_dot_product_attention(vw(q), vw(k), vc, scale=self.scaling,
                                           is_causal=False)
        attn_output = o.transpose(1, 2).reshape(seq_length, heads * head_dim)
        COUNTS["combo_calls"] += 1
        return self.proj(attn_output.contiguous())

    return forward


def apply_vision_combo() -> bool:
    """Idempotently rebind Qwen3VLVisionAttention.forward to the combo path.

    The eager body is fingerprinted first: if a future transformers revision
    changes the per-chunk structure, we leave it alone rather than silently
    alter numerics. Returns True on first install.
    """
    global _INSTALLED, _EAGER_FORWARD
    if _INSTALLED:
        return False

    from transformers.models.qwen3_vl import modeling_qwen3_vl as M

    eager = M.Qwen3VLVisionAttention.forward
    try:
        src = inspect.getsource(eager)
    except (OSError, TypeError):  # pragma: no cover - source unavailable
        src = ""
    if "Process each chunk separately" not in src or "apply_rotary_pos_emb_vision" not in src:
        logger.warning(
            "[A15SDE][vision-combo] Qwen3VLVisionAttention.forward does not match"
            " the expected per-chunk eager body; leaving it unpatched."
        )
        return False

    sft = "/opt/alpagym/sources/runtime"
    if sft not in sys.path:
        sys.path.insert(0, sft)
    import stage1_triton_rope as tr

    # Select the triton backend WITHOUT installing its global module-level
    # patch: combo calls the fused function directly, fallbacks stay HF eager.
    tr._ensure_backend("triton")

    if os.environ.get("A15_VISION_LAYOUT_REUSE") == "1":
        _install_layout_scope(M.Qwen3VLVisionModel)
    _EAGER_FORWARD = eager
    M.Qwen3VLVisionAttention.forward = _make_combo_forward(tr, eager)
    _INSTALLED = True
    atexit.register(
        lambda: logger.info("[A15SDE][vision-combo] final counts %s", COUNTS)
    )
    logger.info(
        "[A15SDE][vision-combo] Qwen3VLVisionAttention.forward rebound to"
        " triton-RoPE + equal-length batched SDPA (inference-only, zero-copy"
        " layout); trainer forward/backward untouched."
    )
    return True


def install() -> bool:
    """Entry point for the gated hook: env opt-in A15_VISION_COMBO=1."""
    ok = apply_vision_combo()
    logger.info("[A15SDE][vision-combo] installed=%s", ok)
    return ok
