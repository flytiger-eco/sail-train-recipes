"""Replay the matrix inputs in isolation on a single visible device."""

import csv
import hashlib
import statistics
from pathlib import Path

import torch


def measure(row):
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = row["mode"] == "high"
    dtype = torch.bfloat16 if row["mode"] == "bf16" else torch.float32
    m, k, n = (int(row[key]) for key in ("m", "k", "n"))
    left, right = row["left"] == "T", row["right"] == "T"
    bias = row["bias"] == "True"
    a = torch.randn((k, m) if left else (m, k), device="cpu", dtype=torch.float32)
    b = torch.randn((n, k) if right else (k, n), device="cpu", dtype=torch.float32)
    c = torch.randn(n, device="cpu", dtype=torch.float32)
    digest = hashlib.sha256()
    for operand in (a, b, c):
        digest.update(operand.numpy().data)
    a, b = a.T if left else a, b.T if right else b
    i = torch.linspace(0, m - 1, 32).long()
    j = torch.linspace(0, n - 1, 32).long()
    ref = a[i].double() @ b[:, j].double()
    if bias:
        ref += c[j].double()
    x, y, z = [t.to(device="cuda", dtype=dtype) for t in (a, b, c)]
    output = torch.empty((m, n), device="cuda", dtype=dtype)

    def run():
        if bias:
            torch.addmm(z, x, y, out=output)
        else:
            torch.mm(x, y, out=output)

    for _ in range(12):
        run()
    torch.cuda.synchronize()
    got = output[i.cuda()[:, None], j.cuda()[None, :]].cpu().double()
    if not torch.isfinite(got).all():
        raise ValueError("Nonfinite output")
    error = (got - ref).norm().item() / ref.norm().item()
    elapsed = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(40):
            run()
        end.record()
        torch.cuda.synchronize()
        elapsed.append(start.elapsed_time(end) / 40)
    return statistics.median(elapsed), error, digest.hexdigest()


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one device for the replay")
    torch.set_num_threads(4)
    print("case,median_ms,relative_l2,input_sha256")
    with Path(__file__).with_name("matrix-inputs.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            print(f'"{row["chart_case"]}"', *measure(row), sep=",", flush=True)
