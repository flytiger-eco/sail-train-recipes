"""Qwen3VL 文本/视觉 RoPE 的可回退运行时补丁，不修改 Transformers 安装文件。

只替换 M.apply_rotary_pos_emb 与 M.apply_rotary_pos_emb_vision。现有视觉 FA3 patch
动态查找后一个入口，因此不用再次改 attention.forward。位置表生成、三轴 mRoPE、
Q/K RMSNorm、参数结构和所有重计算边界全部保留；不修改 Transformers、flash_attn
或 liger_kernel 的安装文件。

支持三种后端，均通过 TRITON_ROPE_BACKEND 或 apply_triton_rope(backend=...) 选择：
- triton：本模块自带完整表核，直接按 stride 读原表，无需复制位置表，且保留 HF 的
  BF16 中间舍入；
- flash：与 Omni 一致，调用已安装 flash_attn 的 rotary_kernel，每次调用整理连续紧凑
  半表，BF16 文本采用 FP32 乘加；
- liger：调用 liger_kernel 的 Qwen3VL RoPE 适配，需单独安装 liger-kernel，BF16 文本
  同样采用 FP32 乘加。

三个后端都支持 CUDA/PPU 上 BF16/FP32、文本 D128（BHSD/BSHD）与视觉 D72（NHD）。
其它输入走原 HF 函数，包括 CPU、可训练位置表和其它 dtype。仅一阶反向已支持。
TRITON_ROPE=1/text/vision 选择入口；默认 triton 后端且不开启补丁。
"""
from __future__ import annotations

from collections import Counter
import inspect
import os

import torch
from torch.autograd.function import once_differentiable
from transformers import TrainerCallback
from transformers.models.qwen3_vl import modeling_qwen3_vl as M
import triton
import triton.language as tl


BACKENDS = ('triton', 'flash', 'liger')
_DEFAULT_BACKEND = 'triton'
_BACKEND = _DEFAULT_BACKEND
_FLASH_KERNEL = None
_LIGER_TEXT = None
_LIGER_VISION = None


_ORIGINAL_TEXT = M.apply_rotary_pos_emb
_ORIGINAL_VISION = M.apply_rotary_pos_emb_vision
_INSTALLED: set[str] = set()
COUNTS = Counter()


@triton.jit
def _rotary_full_table_kernel(
    OUT, X, COS, SIN,
    S, H,
    XB: tl.constexpr, XS: tl.constexpr, XH: tl.constexpr, XD: tl.constexpr,
    CB: tl.constexpr, CS: tl.constexpr, CD: tl.constexpr,
    SB: tl.constexpr, SS: tl.constexpr, SD: tl.constexpr,
    D: tl.constexpr, BACKWARD: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """前后半维配对；反向使用转置映射，不假定 cos/sin 两半相等。"""
    b = tl.program_id(1)
    h = tl.program_id(2)
    s = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    d = tl.arange(0, BLOCK_D)
    partner = (d + D // 2) % D
    mask = (s[:, None] < S) & (d[None, :] < D)
    base = b * XB + s[:, None] * XS + h * XH
    x = tl.load(X + base + d[None, :] * XD, mask, other=0).to(tl.float32)
    xp = tl.load(X + base + partner[None, :] * XD, mask, other=0).to(tl.float32)
    c = tl.load(COS + b * CB + s[:, None] * CS + d[None, :] * CD,
                mask, other=0).to(tl.float32)
    if BACKWARD:
        sn = tl.load(SIN + b * SB + s[:, None] * SS + partner[None, :] * SD,
                     mask, other=0).to(tl.float32)
        rotated = tl.where(d[None, :] < D // 2, xp, -xp)
    else:
        sn = tl.load(SIN + b * SB + s[:, None] * SS + d[None, :] * SD,
                     mask, other=0).to(tl.float32)
        rotated = tl.where(d[None, :] < D // 2, -xp, xp)
    p0 = x * c
    p1 = rotated * sn
    if ROUND_PRODUCTS:
        # 对应 HF 的两个独立 BF16 mul，中间结果不能悄悄保留为 FP32。
        p0 = p0.to(OUT.dtype.element_ty).to(tl.float32)
        p1 = p1.to(OUT.dtype.element_ty).to(tl.float32)
    out = p0 + p1
    offset = ((b * S + s[:, None]) * H + h) * D + d[None, :]
    tl.store(OUT + offset, out, mask)


def _launch(x, cos, sin, fp32_math, backward=False):
    """x 为 BSHD 视图，输出独立连续存储，绝不原地修改共享 QKV。"""
    b, s, h, d = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if out.numel():
        with torch.cuda.device(x.device):
            _rotary_full_table_kernel[(triton.cdiv(s, 8), b, h)](
                out, x, cos, sin, s, h,
                *x.stride(), *cos.stride(), *sin.stride(),
                D=d, BACKWARD=backward,
                ROUND_PRODUCTS=not fp32_math and x.dtype == torch.bfloat16,
                BLOCK_M=8, BLOCK_D=triton.next_power_of_2(d),
                num_warps=4, enable_fp_fusion=False,
            )
        COUNTS['backward_launches' if backward else 'forward_launches'] += 1
    return out


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, fp32_math):
        ctx.save_for_backward(cos, sin)
        ctx.fp32_math = fp32_math
        return _launch(x, cos, sin, fp32_math)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        return _launch(grad_output, cos, sin, ctx.fp32_math, backward=True), None, None, None


class _FlashRoPE(torch.autograd.Function):
    """复用 flash_attn 现成 rotary_kernel；与 Omni 一致按 CONJUGATE 做反向。"""

    @staticmethod
    def forward(ctx, x, tables):
        # 表是新建的常量，仍用 save_for_backward 以保留版本检查。
        ctx.save_for_backward(*tables)
        return _flash_launch(x, *tables)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        return _flash_launch(grad_output, *ctx.saved_tensors, conjugate=True), None


def _ensure_backend(backend=None):
    """选择并初始化后端；重复调用幂等，非法值立即失败。"""
    global _BACKEND, _FLASH_KERNEL, _LIGER_TEXT, _LIGER_VISION
    if backend is None:
        # 未显式指定时：环境变量优先，否则回到固定默认 triton（不依赖调用历史）。
        backend = os.environ.get('TRITON_ROPE_BACKEND', _DEFAULT_BACKEND)
    if backend not in BACKENDS:
        raise ValueError(f'TRITON_ROPE_BACKEND 必须是 {BACKENDS}，实际为：{backend!r}')
    if backend == 'flash' and _FLASH_KERNEL is None:
        from flash_attn.ops.triton.rotary import rotary_kernel
        _FLASH_KERNEL = rotary_kernel
    if backend == 'liger' and _LIGER_TEXT is None:
        from liger_kernel.transformers.rope import (
            liger_rotary_pos_emb, liger_rotary_pos_emb_vision,
        )
        _LIGER_TEXT = liger_rotary_pos_emb
        _LIGER_VISION = liger_rotary_pos_emb_vision
    _BACKEND = backend
    return backend


def _flash_half_tables(cos, sin, half):
    """把 HF 位置表整理成 flash_attn 要求的连续紧凑半表。"""
    rows = cos.shape[0] * cos.shape[1] if cos.dim() == 3 else cos.shape[0]
    cos_flat = cos.reshape(rows, cos.shape[-1]) if cos.is_contiguous() else cos.contiguous().reshape(rows, -1)
    sin_flat = sin.reshape(rows, sin.shape[-1]) if sin.is_contiguous() else sin.contiguous().reshape(rows, -1)
    cos_half = cos_flat[:, :half].contiguous()
    sin_half = sin_flat[:, :half].contiguous()
    COUNTS['flash_table_builds'] += 1
    return cos_half, sin_half


def _flash_launch(x, cos_half, sin_half, conjugate=False):
    """x 为 BSHD；按 [1,B*S,H,D] 送入现成 kernel，输出独立连续存储。"""
    b, s, h, d = x.shape
    n = b * s
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if n:
        flat = x.reshape(1, n, h, d)
        out_flat = out.reshape(1, n, h, d)
        with torch.cuda.device(x.device):
            # 前 17 个参数按位传递，后 6 个 constexpr 用关键字；该 kernel 不接受
            # 额外的位置参数。
            _FLASH_KERNEL[(triton.cdiv(n, 8), 1, h)](
                out_flat, flat, cos_half, sin_half, None, 0, n, d, n,
                *out_flat.stride(), *flat.stride(),
                BLOCK_K=128, IS_SEQLEN_OFFSETS_TENSOR=False, IS_VARLEN=False,
                INTERLEAVED=False, CONJUGATE=conjugate, BLOCK_M=8,
                num_warps=4,
                # 与 Omni 首版一致，不让编译器把分开的乘加合成 FMA。
                enable_fp_fusion=False,
            )
        COUNTS['backward_launches' if conjugate else 'forward_launches'] += 1
    return out


def _flash_supported(q, k, cos, sin, vision, unsqueeze_dim=1):
    if not _triton_supported(q, k, cos, sin, vision, unsqueeze_dim):
        return False
    if vision:
        # 共用一个半表要求 Q/K 同 dtype，否则拆成两次建表得不偿失。
        if q.dtype != k.dtype:
            return False
    elif cos.dim() != 3:
        return False
    half = cos.shape[-1] // 2
    # 现成 kernel 只读前半表并假定后半重复，必须先证明该前提成立。
    return (torch.equal(cos[..., :half], cos[..., half:])
            and torch.equal(sin[..., :half], sin[..., half:]))


def _liger_supported(q, k, cos, sin, vision, unsqueeze_dim=1):
    if not _triton_supported(q, k, cos, sin, vision, unsqueeze_dim):
        return False
    # liger 的 kernel 忽略 head/末维 stride，非连续末维会被静默算错。
    if any(t.stride(-1) != 1 for t in (q, k)):
        return False
    # liger 的视觉包装自行转 FP32，文本路径则要求 Q/K 与表同 dtype。
    if not vision and cos.dtype != q.dtype:
        return False
    half = cos.shape[-1] // 2
    return (torch.equal(cos[..., :half], cos[..., half:])
            and torch.equal(sin[..., :half], sin[..., half:]))


def _apply_pair(q, k, cos, sin, vision, fp32_math, unsqueeze_dim=1):
    """按当前后端旋转一对 Q/K；q/k 已整理成该后端期望的布局。"""
    if _BACKEND == 'flash':
        # 一次调用只整理一份半表，Q 与 K 共用；ctx 持有引用直到反向结束。
        tables = _flash_half_tables(cos, sin, cos.shape[-1] // 2)
        return _FlashRoPE.apply(q, tables), _FlashRoPE.apply(k, tables)
    if _BACKEND == 'liger':
        if vision:
            # liger 视觉包装内部做 q.to(float32)：BF16 会拷贝故安全，但 float32 是
            # no-op，会让 rope_forward 原地写回调用方张量；float32 先克隆断开别名。
            if q.dtype == torch.float32:
                q, k = q.clone(), k.clone()
            return _LIGER_VISION(q, k, cos, sin)
        return _LIGER_TEXT(q, k, cos, sin, None, unsqueeze_dim)
    return _RoPE.apply(q, cos, sin, fp32_math), _RoPE.apply(k, cos, sin, fp32_math)


def _triton_supported(q, k, cos, sin, vision, unsqueeze_dim=1):
    """仅接管已明确覆盖的输入，保留原函数处理其余签名/广播/类型语义。"""
    if torch.compiler.is_compiling():
        return False
    values = (q, k, cos, sin)
    if not all(isinstance(t, torch.Tensor) for t in values):
        return False
    if not all(t.is_cuda and t.device == q.device for t in values):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if any(t.dtype not in (torch.bfloat16, torch.float32) for t in values):
        return False
    if any(any(st < 0 for st in t.stride()) for t in values):
        return False
    if cos.shape != sin.shape or cos.dtype != sin.dtype:
        return False
    if vision:
        return (q.ndim == k.ndim == 3 and q.shape == k.shape and q.shape[-1] == 72
                and cos.shape == (q.shape[0], 72))
    if unsqueeze_dim not in (1, 2) or q.ndim != 4 or k.ndim != 4:
        return False
    seq_axis = 2 if unsqueeze_dim == 1 else 1
    return (q.shape[-1] == k.shape[-1] == 128 and q.shape[0] == k.shape[0]
            and q.shape[seq_axis] == k.shape[seq_axis]
            and cos.shape == (q.shape[0], q.shape[seq_axis], 128)
            and q.dtype == k.dtype == cos.dtype)


def _supported(q, k, cos, sin, vision, unsqueeze_dim=1):
    """三个后端共用基础检查，再按各自能力追加约束；不满足则回退原 HF。"""
    if not _triton_supported(q, k, cos, sin, vision, unsqueeze_dim):
        return False
    if _BACKEND == 'flash':
        return _flash_supported(q, k, cos, sin, vision, unsqueeze_dim)
    if _BACKEND == 'liger':
        return _liger_supported(q, k, cos, sin, vision, unsqueeze_dim)
    return True


def fused_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """文本：保留原三轴表和 GQA 不同头数；舍入语义随后端而异。"""
    if not _supported(q, k, cos, sin, vision=False, unsqueeze_dim=unsqueeze_dim):
        COUNTS['text_fallbacks'] += 1
        return _ORIGINAL_TEXT(q, k, cos, sin, position_ids, unsqueeze_dim)
    COUNTS['text_calls'] += 1
    COUNTS[f'{_BACKEND}_text_calls'] += 1
    if _BACKEND == 'liger':
        # liger 内部自行做 BHSD↔BSHD 转置，再转一次会得到错误结果。
        if unsqueeze_dim == 2:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        # liger 的 rope_forward 会对 q.transpose(1,2).contiguous() 原地写回；若交给它
        # 的是别名视图（如 BSHD 转置而来或投影输出的转置视图），写回会污染调用方张量。
        # 先确保 BHSD 连续即可断开别名：已连续时 contiguous() 是 no-op，非连续时才拷贝。
        q, k = q.contiguous(), k.contiguous()
        qo, ko = _apply_pair(q, k, cos, sin, vision=False, fp32_math=False,
                             unsqueeze_dim=unsqueeze_dim)
        if unsqueeze_dim == 2:
            qo, ko = qo.transpose(1, 2), ko.transpose(1, 2)
        return qo, ko
    if unsqueeze_dim == 1:
        q, k = q.transpose(1, 2), k.transpose(1, 2)
    qo, ko = _apply_pair(q, k, cos, sin, vision=False, fp32_math=False,
                         unsqueeze_dim=unsqueeze_dim)
    if unsqueeze_dim == 1:
        qo, ko = qo.transpose(1, 2), ko.transpose(1, 2)
    return qo, ko


def fused_apply_rotary_pos_emb_vision(q, k, cos, sin):
    """视觉：可用于训练和逐层重计算；liger 后端自行处理 FP32 与 dtype 转回。"""
    if not _supported(q, k, cos, sin, vision=True):
        COUNTS['vision_fallbacks'] += 1
        return _ORIGINAL_VISION(q, k, cos, sin)
    COUNTS['vision_calls'] += 1
    COUNTS[f'{_BACKEND}_vision_calls'] += 1
    if _BACKEND == 'liger':
        return _apply_pair(q, k, cos, sin, vision=True, fp32_math=True)
    cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    qo, ko = _apply_pair(q.unsqueeze(0), k.unsqueeze(0), cos, sin,
                         vision=True, fp32_math=True)
    return qo.squeeze(0), ko.squeeze(0)


def _entries():
    return {
        'text': ('apply_rotary_pos_emb', _ORIGINAL_TEXT, fused_apply_rotary_pos_emb),
        'vision': ('apply_rotary_pos_emb_vision', _ORIGINAL_VISION,
                   fused_apply_rotary_pos_emb_vision),
    }


def apply_triton_rope(text=True, vision=True, backend=None, verbose=True):
    """原子校验后安装；幂等且拒绝覆盖其它补丁。可只开启文本或视觉。"""
    if not isinstance(text, bool) or not isinstance(vision, bool) or not (text or vision):
        raise ValueError('text/vision 必须为布尔值，且至少开启一个入口')
    active = _ensure_backend(backend)
    entries = _entries()
    wanted = [name for name, enabled in (('text', text), ('vision', vision)) if enabled]
    for name in wanted:
        attr, original, replacement = entries[name]
        expected = replacement if name in _INSTALLED else original
        if getattr(M, attr) is not expected:
            raise RuntimeError(f'{attr} 已被其它补丁覆盖，拒绝继续')
        if name not in _INSTALLED:
            if original.__module__ != M.__name__:
                raise RuntimeError(f'{attr} 不是原 HF 实现，拒绝覆盖')
            source = inspect.getsource(original)
            markers = ['(q * cos) + (rotate_half(q) * sin)',
                       '(k * cos) + (rotate_half(k) * sin)']
            if name == 'vision':
                markers += ['q.float(), k.float()', 'q_embed.to(orig_q_dtype)']
            else:
                markers += ['cos.unsqueeze(unsqueeze_dim)', 'sin.unsqueeze(unsqueeze_dim)']
            if any(marker not in source for marker in markers):
                raise RuntimeError(f'{attr} 源码结构变化，拒绝静默替换')
            if inspect.signature(original) != inspect.signature(replacement):
                # 视觉原函数有类型标注，比较参数名/默认值而不比较注解。
                old = [(p.name, p.kind, p.default) for p in inspect.signature(original).parameters.values()]
                new = [(p.name, p.kind, p.default) for p in inspect.signature(replacement).parameters.values()]
                if old != new:
                    raise RuntimeError(f'{attr} 参数签名变化，拒绝替换')
    half_source = inspect.getsource(M.rotate_half)
    if any(part not in half_source for part in ('x.shape[-1] // 2', 'torch.cat((-x2, x1), dim=-1)')):
        raise RuntimeError('rotate_half 配对语义变化，拒绝替换')
    changed = False
    for name in wanted:
        if name not in _INSTALLED:
            attr, _, replacement = entries[name]
            setattr(M, attr, replacement)
            _INSTALLED.add(name)
            changed = True
    if verbose:
        print(f'[triton_rope] 后端 {active}，已启用 {sorted(_INSTALLED)}；'
              f'未修改位置表生成', flush=True)
    return changed


def remove_triton_rope():
    """恢复本模块拥有的入口；未完成的 autograd 图仍持有自己的位置表。"""
    entries = _entries()
    for name in _INSTALLED:
        attr, _, replacement = entries[name]
        if getattr(M, attr) is not replacement:
            raise RuntimeError(f'{attr} 被其它补丁覆盖，拒绝卸载对方入口')
    for name in _INSTALLED:
        attr, original, _ = entries[name]
        setattr(M, attr, original)
    changed = bool(_INSTALLED)
    _INSTALLED.clear()
    return changed


class TritonRoPECallback(TrainerCallback):
    def __init__(self, text=True, vision=True, backend=None):
        self.text = text
        self.vision = vision
        self.backend = backend

    def on_train_begin(self, args, state, control, **kwargs):
        apply_triton_rope(self.text, self.vision, self.backend, verbose=False)
        print(f'[triton_rope] rank{args.process_index} 后端 {_BACKEND} '
              f'已启用 {sorted(_INSTALLED)}', flush=True)
