"""Check basic forward and backward on one assigned torch.cuda device."""

import argparse
import json
import os
import socket
import sys


DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def probe(torch, index, precision):
    if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
        raise RuntimeError(f"logical device {index} unavailable in this worker")
    dtype = getattr(torch, DTYPES[precision])
    device = torch.device("cuda", index)
    with torch.cuda.device(index):
        left = torch.ones((2, 2), device=device, dtype=dtype, requires_grad=True)
        right = torch.ones_like(left, requires_grad=True)
        product = left @ right
        product.sum().backward()
        torch.cuda.synchronize(index)
        for name, value in (("product", product), ("left.grad", left.grad),
                            ("right.grad", right.grad)):
            if value is None or value.device != device or value.dtype != dtype:
                raise RuntimeError(f"{name} missing or on unexpected device or dtype")
            if value.tolist() != [[2, 2], [2, 2]]:
                raise RuntimeError(f"unexpected values in {name}")
        return dict(scope="torch_matmul_backward", device_index=index,
                    device_name=torch.cuda.get_device_name(index),
                    dtype=precision, torch_version=str(torch.__version__))


def check_runtime_identity():
    # Some device runtimes crash in is_available() for an unmapped container UID.
    if os.name == "posix":
        import pwd
        try:
            pwd.getpwuid(os.geteuid())
        except KeyError as error:
            raise RuntimeError(
                "unmapped process UID, verify the container user with the operator "
                "and retry with an approved non-root account before device initialization"
            ) from error


def main(output=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device-index", type=int, required=True,
                        help="assigned logical index inside this worker")
    parser.add_argument("--dtype", choices=DTYPES, required=True)
    parser.add_argument("--check-hostname", action="store_true",
                        help="also check local hostname resolution before standalone rendezvous")
    args = parser.parse_args()
    if args.device_index < 0:
        parser.error("--device-index must be nonnegative")
    try:
        check_runtime_identity()
        if args.check_hostname:
            try:
                socket.getaddrinfo(socket.gethostname(), None, type=socket.SOCK_STREAM)
            except OSError as error:
                raise RuntimeError(
                    "local hostname lookup failed, check the standalone rendezvous address "
                    "inside the worker environment before launching ranks"
                ) from error
        import torch
        report = probe(torch, args.device_index, args.dtype)
        if args.check_hostname:
            report["hostname_lookup"] = "resolved"
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        print(f"Device probe failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report), file=output)
    return 0


if __name__ == "__main__":
    # Native libraries may write diagnostics directly to fd 1 during import or
    # shutdown. Reserve the original stdout for a single parseable report.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        sys.exit(main(output))
