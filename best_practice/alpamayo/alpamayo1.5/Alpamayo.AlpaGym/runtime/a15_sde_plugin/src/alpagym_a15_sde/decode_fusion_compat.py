"""Enable cached decoding and Triton RoPE. Reserve room for 64 expert tokens after generation."""
from __future__ import annotations

import atexit
import inspect
import logging
import os
import sys
import threading
import time

import torch

logger = logging.getLogger(__name__)

_INSTALLED = False
_EAGER_CACHE_PREP = None
_EAGER_TEXT_ROPE = None
COUNTS = {"prealloc_calls": 0, "generate_passthrough": 0,
          "prealloc_slice_copy_calls": 0,
          "rope_fused_calls": 0, "rope_fallback_calls": 0}

# ---------------------------------------------------------------- 诊断：同进程 ABAB
# 仅在 A15_DF_ABAB 非空时生效；不改数值路径，只决定当前批次走哪条实现。
# cycle4 按墙钟窗轮转，仅适用于不与训练周期共振的场景；batch4 在每次 generate
# 入口轮转并用线程本地状态固定整批，避免约 240s 训练步与 4x60s 窗口共振。
# 四态均为 combo -> df -> 仅prealloc -> 仅rope，一轮即可分解两个组件。
_ABAB_MODE = os.environ.get("A15_DF_ABAB", "")
_ABAB_WINDOW = float(os.environ.get("A15_DF_ABAB_WINDOW", "60"))
_ABAB_STATES = ("combo", "df", "prealloc", "rope")
_ABAB_BATCH_INDEX = 0
_ABAB_LOCAL = threading.local()

# 仅诊断：不加 CUDA 同步，测 DynamicLayer/PreallocLayer.update 的 CPU 提交成本。
# 在下一次 generate 入口输出上一批数据；按 n 分开即可区分 prefill/decode/expert。
_UPDATE_TIMING = os.environ.get("A15_DF_UPDATE_TIMING", "0") == "1"
_UPDATE_LOCAL = threading.local()


def _wrap_update_timing(owner, kind: str) -> None:
    orig_update = owner.update

    def update(self, *args, **kwargs):
        key_states = args[0] if args else kwargs["key_states"]
        n = int(key_states.shape[-2])
        t0 = time.perf_counter()
        try:
            return orig_update(self, *args, **kwargs)
        finally:
            stats = getattr(_UPDATE_LOCAL, "stats", None)
            if stats is None:
                stats = {}
                _UPDATE_LOCAL.stats = stats
            row = stats.setdefault((kind, n), [0, 0.0])
            row[0] += 1
            row[1] += time.perf_counter() - t0

    update.__a15_update_timing__ = True
    owner.update = update


def _flush_update_timing() -> None:
    stats = getattr(_UPDATE_LOCAL, "stats", None)
    if not stats:
        return
    fields = []
    for (kind, n), (calls, total) in sorted(stats.items()):
        fields.append(
            f"{kind}.n{n}=calls:{calls},host:{total:.6f}s,avg:{1e6 * total / calls:.1f}us"
        )
    logger.info(
        "[A15SDE][update-timing] previous_state=%s %s",
        getattr(_ABAB_LOCAL, "state", "na"), " ".join(fields),
    )
    _UPDATE_LOCAL.stats = {}


def _install_prealloc_slice_copy() -> None:
    """顺序 append 用切片 copy_，避开 RL 中 host 昂贵的 index_copy_。

    PreallocCache 仅由本模块注入 HF generate，并由 expert 在同一序列末尾 append；
    两条路径的 cache_position 都等于 cumulative_length 开始的连续范围。
    该私有 cache 不接受调用方提供的非连续写入位置；默认安装，环境变量可回退。
    """
    from _a15_prealloc_cache import PreallocLayer

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        n = key_states.shape[-2]
        start = self.cumulative_length
        self.keys[:, :, start:start + n, :].copy_(key_states.to(self.dtype))
        self.values[:, :, start:start + n, :].copy_(value_states.to(self.dtype))
        self.cumulative_length += n
        COUNTS["prealloc_slice_copy_calls"] += 1
        return (self.keys[:, :, :self.cumulative_length, :],
                self.values[:, :, :self.cumulative_length, :])

    PreallocLayer.update = update
    logger.info("[A15SDE][decode-fusion] prealloc sequential slice-copy installed")


def _install_update_timing() -> None:
    from transformers.cache_utils import DynamicLayer
    from _a15_prealloc_cache import PreallocLayer

    for owner, kind in ((DynamicLayer, "dynamic"), (PreallocLayer, "prealloc")):
        if not getattr(owner.update, "__a15_update_timing__", False):
            _wrap_update_timing(owner, kind)
    atexit.register(_flush_update_timing)
    logger.info("[A15SDE][decode-fusion] update host timing installed")


def _abab_state() -> str:
    """返回当前臂；batch4 在 generate 入口选定后，整批保持固定。"""
    if _ABAB_MODE == "batch4":
        return getattr(_ABAB_LOCAL, "state", "combo")
    if not _ABAB_MODE:
        return "df"
    idx = int(time.time() / _ABAB_WINDOW)
    if _ABAB_MODE == "cycle4":
        return _ABAB_STATES[idx % 4]
    # 单组件两臂交替：off -> on
    return _ABAB_MODE if idx % 2 else "combo"


def _advance_abab_state() -> str:
    """cache-prep 每次 generate 调一次；避免墙钟窗与训练步周期共振。"""
    global _ABAB_BATCH_INDEX
    if _ABAB_MODE != "batch4":
        return _abab_state()
    state = _ABAB_STATES[_ABAB_BATCH_INDEX % 4]
    _ABAB_BATCH_INDEX += 1
    _ABAB_LOCAL.state = state
    return state


def _install_debug_guard():
    """A15_PREALLOC_DEBUG=1：把异步 device-side assert 变成带现场的 Python 异常。

    仅排查用：每次 update 同步校验 cp 范围/形状（有性能代价，不进性能臂）。
    """
    from _a15_prealloc_cache import PreallocLayer
    orig_update = PreallocLayer.update

    def update(self, key_states, value_states, cache_kwargs=None):
        n = key_states.shape[-2]
        cp = cache_kwargs.get("cache_position") if cache_kwargs is not None else None
        if cp is None:
            cp = torch.arange(self.cumulative_length, self.cumulative_length + n,
                              device=key_states.device)
        if self.is_initialized and cp.numel():
            lo, hi = int(cp.min().item()), int(cp.max().item())
            if (cp.numel() != n or hi >= self.max_cache_len
                    or key_states.shape[0] != self.keys.shape[0]
                    or key_states.shape[1] != self.keys.shape[1]
                    or key_states.shape[3] != self.keys.shape[3]):
                raise RuntimeError(
                    f"[prealloc-debug] update 越界/形状不符: cp=[{lo},{hi}] n={n} "
                    f"cum={self.cumulative_length} cap={self.max_cache_len} "
                    f"ks.shape={tuple(key_states.shape)} buf.shape={tuple(self.keys.shape)}")
        return orig_update(self, key_states, value_states, cache_kwargs)

    PreallocLayer.update = update
    logger.info("[A15SDE][decode-fusion] prealloc debug guard installed")


def _make_prealloc_cache_prep(orig_prep):
    from transformers.cache_utils import DynamicCache
    from transformers.generation.utils import GenerationMode
    from _a15_prealloc_cache import PreallocCache

    def _prepare_cache_for_generation(self, generation_config, model_kwargs,
                                      generation_mode, batch_size,
                                      max_cache_length):
        if _UPDATE_TIMING:
            _flush_update_timing()
        out = orig_prep(self, generation_config, model_kwargs,
                        generation_mode, batch_size, max_cache_length)
        cache = model_kwargs.get("past_key_values")
        state = _advance_abab_state()
        eligible = (
            isinstance(cache, DynamicCache)
            and type(cache) is DynamicCache
            and cache.get_seq_length() == 0
            and generation_mode in (GenerationMode.SAMPLE,
                                    GenerationMode.GREEDY_SEARCH)
            and not torch.is_grad_enabled()
        )
        used = False
        if eligible and state in ("df", "prealloc"):
            model_kwargs["past_key_values"] = PreallocCache(
                self.config, int(max_cache_length) + 128)
            COUNTS["prealloc_calls"] += 1
            used = True
        else:
            COUNTS["generate_passthrough"] += 1
        if _ABAB_MODE:
            logger.info(
                "[A15SDE][df-abab] state=%s eligible=%s used_prealloc=%s "
                "max_cache_length=%s batch_size=%s counts=%s",
                state, eligible, used, int(max_cache_length), batch_size,
                dict(COUNTS),
            )
        return out

    return _prepare_cache_for_generation


def _make_text_rope(tr, eager_rope):
    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        state = _abab_state()
        if (
            state not in ("df", "rope")
            or not q.is_cuda
            or not q.is_floating_point()
            or (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad))
        ):
            COUNTS["rope_fallback_calls"] += 1
            return eager_rope(q, k, cos, sin, position_ids, unsqueeze_dim)
        COUNTS["rope_fused_calls"] += 1
        return tr.fused_apply_rotary_pos_emb(q, k, cos, sin, position_ids,
                                             unsqueeze_dim)

    return apply_rotary_pos_emb


def apply_decode_fusion() -> bool:
    """Idempotently install prealloc-KV cache prep + fused text RoPE.

    Both eager bodies are fingerprinted first: if a future transformers
    revision changes the structure, we leave them alone rather than silently
    alter numerics. Returns True on first install.
    """
    global _INSTALLED, _EAGER_CACHE_PREP, _EAGER_TEXT_ROPE
    if _INSTALLED:
        return False

    from transformers.models.qwen3_vl import modeling_qwen3_vl as M

    # 重入守卫：上面这句 import 可能触发 sitecustomize 钩子抢先完成安装
    # （同一模块实例），此时直接返回，避免对已包装函数重复指纹报警。
    if _INSTALLED:
        return False

    # --- text RoPE fingerprint (same markers as stage1_triton_rope) ---
    eager_rope = M.apply_rotary_pos_emb
    try:
        src = inspect.getsource(eager_rope)
    except (OSError, TypeError):  # pragma: no cover
        src = ""
    markers = ["(q * cos) + (rotate_half(q) * sin)",
               "(k * cos) + (rotate_half(k) * sin)",
               "cos.unsqueeze(unsqueeze_dim)", "sin.unsqueeze(unsqueeze_dim)"]
    if any(m not in src for m in markers):
        logger.warning(
            "[A15SDE][decode-fusion] apply_rotary_pos_emb does not match the"
            " expected HF eager body; leaving it unpatched."
        )
        return False

    # --- cache-prep fingerprint: 只确认是 HF 原生未包装入口 ---
    prep = M.Qwen3VLForConditionalGeneration._prepare_cache_for_generation
    if getattr(prep, "__a15_decode_fusion__", False):
        return False
    if prep.__module__ != "transformers.generation.utils":
        logger.warning(
            "[A15SDE][decode-fusion] _prepare_cache_for_generation is not the"
            " stock HF entry (%s); leaving it unpatched.", prep.__module__
        )
        return False
    try:
        prep_src = inspect.getsource(prep)
    except (OSError, TypeError):  # pragma: no cover
        prep_src = ""
    if "model_kwargs[cache_name] = DynamicCache(**dynamic_cache_kwargs)" not in prep_src:
        logger.warning(
            "[A15SDE][decode-fusion] _prepare_cache_for_generation does not"
            " match the expected HF body; leaving it unpatched."
        )
        return False

    sft = "/opt/alpagym/sources/runtime"
    if sft not in sys.path:
        sys.path.insert(0, sft)
    import stage1_triton_rope as tr

    # 只选后端，不装它的全局补丁（与 vision_combo_compat 同一契约）。
    tr._ensure_backend("triton")

    _EAGER_TEXT_ROPE = eager_rope
    _EAGER_CACHE_PREP = prep
    if os.environ.get("A15_PREALLOC_DEBUG") == "1":
        _install_debug_guard()
    if os.environ.get("A15_DF_PREALLOC_SLICE_COPY", "1") != "0":
        _install_prealloc_slice_copy()
    if _UPDATE_TIMING:
        _install_update_timing()
    M.apply_rotary_pos_emb = _make_text_rope(tr, eager_rope)
    wrapped = _make_prealloc_cache_prep(prep)
    wrapped.__a15_decode_fusion__ = True
    M.Qwen3VLForConditionalGeneration._prepare_cache_for_generation = wrapped
    _INSTALLED = True
    atexit.register(
        lambda: logger.info("[A15SDE][decode-fusion] final counts %s", COUNTS)
    )
    logger.info(
        "[A15SDE][decode-fusion] _prepare_cache_for_generation rebound to"
        " PreallocCache injection and apply_rotary_pos_emb to triton text"
        " RoPE (inference-only; trainer forward/backward untouched)."
    )
    return True


def install() -> bool:
    """Entry point for the gated hook: env opt-in A15_DECODE_FUSION=1."""
    ok = apply_decode_fusion()
    logger.info("[A15SDE][decode-fusion] installed=%s", ok)
    return ok
