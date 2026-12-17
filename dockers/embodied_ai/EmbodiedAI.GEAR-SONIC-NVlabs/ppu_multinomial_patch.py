# PPU workaround: torch 2.7.0+v0.2.0.ppu2.2.1 (cp310) multinomial CUDA kernel
# fails with "invalid configuration argument" for replacement=True (verified
# 2026-12-01 sweep: replacement=False / rand / cumsum / searchsorted all work).
# Override aten::multinomial CUDA dispatch:
#   replacement=True  -> inverse-CDF sampling via cumsum + searchsorted
#                        (mathematically equivalent categorical sampling)
#   replacement=False -> CPU fallback (native CPU kernel verified working)
import torch

_LIB = torch.library.Library("aten", "IMPL")


def _multinomial_cuda(self, num_samples, replacement=False, *, generator=None):
    if self.dim() not in (1, 2):
        raise RuntimeError("multinomial only supports 1D or 2D probability tensors")
    if not replacement:
        # native CUDA no-replacement kernel works, but dispatch is overridden;
        # CPU path is semantically identical (keep generator on CPU draw)
        out = torch.multinomial(
            self.detach().cpu(), num_samples, replacement=False,
            generator=None if generator is None else generator,
        )
        return out.to(self.device)
    # replacement=True: inverse-CDF sampling with verified-working ops
    p = self.detach().float()
    total = p.sum(dim=-1, keepdim=True)
    if bool((total <= 0).any()):
        raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
    cdf = torch.cumsum(p / total, dim=-1)
    if generator is not None:
        u = torch.rand(self.shape[:-1] + (num_samples,), device=self.device, generator=generator)
    else:
        u = torch.rand(self.shape[:-1] + (num_samples,), device=self.device)
    if self.dim() == 1:
        idx = torch.searchsorted(cdf, u)
    else:
        idx = torch.searchsorted(cdf, u)  # batched row-wise
    return idx.clamp(max=self.size(-1) - 1).long()


_LIB.impl("multinomial", _multinomial_cuda, "CUDA")
print("[PPU-MULTINOMIAL-PATCH] aten::multinomial CUDA override active (inverse-CDF)", flush=True)