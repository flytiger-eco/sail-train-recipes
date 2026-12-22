# PPU workaround: torch 2.7.0+v0.2.0.ppu2.2.1 (cp310) bincount CUDA kernel
# SIGFPE (rc=136) for ANY non-empty input (verified 2026-12-01 per-case sweep:
# n=1/2/64/4096 all crash; empty input OK; CPU bincount OK).
# Override aten::bincount CUDA dispatch:
#   weights=None    -> scatter_add of ones (pure-GPU, ops verified working)
#   weights present -> CPU fallback (native CPU kernel verified working)
import torch

_LIB = torch.library.Library("aten", "IMPL")


def _bincount_cuda(self, weights=None, minlength=0):
    if self.dim() != 1:
        raise RuntimeError("bincount only supports 1D tensors")
    if self.numel() == 0:
        size = max(int(minlength), 0)
        dtype = weights.dtype if weights is not None else torch.int64
        return torch.zeros(size, dtype=dtype, device=self.device)
    if weights is None:
        n = int(self.max().item()) + 1
        size = max(n, int(minlength))
        out = torch.zeros(size, dtype=torch.int64, device=self.device)
        out.scatter_add_(0, self.long(), torch.ones_like(self, dtype=torch.int64))
        return out
    out = torch.bincount(
        self.detach().cpu(),
        weights=None if weights is None else weights.detach().cpu(),
        minlength=minlength,
    )
    return out.to(self.device)


_LIB.impl("bincount", _bincount_cuda, "CUDA")
print("[PPU-BINCOUNT-PATCH] aten::bincount CUDA override active (scatter_add/CPU)", flush=True)