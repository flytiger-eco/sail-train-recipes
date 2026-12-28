# PPU workaround: torch 2.7.0+v0.2.0.ppu2.2.1 (cp310) CatArrayBatchedCopy kernel
# fails with "CUDA error: invalid configuration argument" for ALL shapes/dtypes
# (verified 2026-12-01; system torch 2.10 cp312 cat works, so it is a cp310-build
# kernel-launch defect, not SDK/device). copy_/narrow/empty are verified working.
# Override aten::cat CUDA dispatch with an empty+narrow+copy_ implementation.
# autograd flows through the original cat autograd kernel which re-dispatch to
# this override (verified: grad correctness, stack/meshgrid/empty-tensor cases).
import torch

_LIB = torch.library.Library("aten", "IMPL")


def _cat_cuda(tensors, dim=0):
    ts = list(tensors)
    if len(ts) == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    if ts[0].dim() == 0:
        raise RuntimeError("torch.cat(): zero-dimensional tensors cannot be concatenated")
    dim = dim % ts[0].dim()
    # result_type only accepts 2 args; fold pairwise for >2 tensors (stack of 3+)
    dtype = ts[0].dtype
    for t in ts[1:]:
        dtype = torch.result_type(torch.empty(0, dtype=dtype), t)
    sizes = list(ts[0].shape)
    sizes[dim] = sum(t.size(dim) for t in ts)
    out = torch.empty(sizes, dtype=dtype, device=ts[0].device)
    off = 0
    for t in ts:
        n = t.size(dim)
        if n > 0:
            out.narrow(dim, off, n).copy_(t)
        off += n
    return out


def _cat_out_cuda(tensors, dim=0, *, out):
    r = _cat_cuda(tensors, dim)
    if out.shape != r.shape:
        out.resize_(r.shape)
    out.copy_(r)
    return out


_LIB.impl("cat", _cat_cuda, "CUDA")
_LIB.impl("cat.out", _cat_out_cuda, "CUDA")
print("[PPU-CAT-PATCH] aten::cat CUDA override active (copy-based)", flush=True)