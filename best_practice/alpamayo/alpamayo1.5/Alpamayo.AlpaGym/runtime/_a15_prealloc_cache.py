"""Grow the KV cache in a preallocated buffer. Cropping only changes its logical length."""
import torch
from transformers.cache_utils import Cache, CacheLayerMixin


class PreallocLayer(CacheLayerMixin):
    is_compileable = False
    is_sliding = False

    def __init__(self, max_cache_len: int):
        super().__init__()
        self.max_cache_len = max_cache_len
        self.cumulative_length = 0

    def lazy_initialization(self, key_states: torch.Tensor):
        b, nh, _, hd = key_states.shape
        self.dtype, self.device = key_states.dtype, key_states.device
        shape = (b, nh, self.max_cache_len, hd)
        self.keys = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.values = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.is_initialized = True

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        n = key_states.shape[-2]
        cp = cache_kwargs.get("cache_position") if cache_kwargs is not None else None
        if cp is None:
            cp = torch.arange(self.cumulative_length, self.cumulative_length + n,
                              device=self.device)
        # dtype 必须严格一致（index_copy_ 不做提升）；生产 cat 会自动提升，
        # 故这里对齐到 buffer dtype 以保持与生产相同的数值路径。
        self.keys.index_copy_(2, cp, key_states.to(self.dtype))
        self.values.index_copy_(2, cp, value_states.to(self.dtype))
        self.cumulative_length += n
        return (self.keys[:, :, :self.cumulative_length, :],
                self.values[:, :, :self.cumulative_length, :])

    def get_mask_sizes(self, cache_position):
        # 与 DynamicLayer 一致：已写入量 + 本次 query 长度
        return self.cumulative_length + cache_position.shape[0], 0

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.cumulative_length - abs(max_length)
        self.cumulative_length = min(self.cumulative_length, max(0, max_length))

    def reset(self) -> None:
        self.cumulative_length = 0
        self.keys = None
        self.values = None
        self.is_initialized = False

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.cumulative_length > 0:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
            self.values = self.values.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices) -> None:
        if self.cumulative_length > 0:
            self.keys = self.keys[indices, ...]
            self.values = self.values[indices, ...]

    def reorder_cache(self, beam_idx) -> None:
        if self.cumulative_length > 0:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
            self.values = self.values.index_select(0, beam_idx.to(self.values.device))


class PreallocCache(Cache):
    """按 config 的层数预建 PreallocLayer；对外接口与 DynamicCache 等价。"""

    def __init__(self, config, max_cache_len: int):
        tcfg = config.get_text_config(decoder=True)
        n = tcfg.num_hidden_layers
        if hasattr(tcfg, "num_kv_shared_layers"):
            n -= tcfg.num_kv_shared_layers
        super().__init__(layers=[PreallocLayer(max_cache_len) for _ in range(n)])
