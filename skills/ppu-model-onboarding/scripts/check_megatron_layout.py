"""Check fixed-batch Megatron arithmetic and optional contiguous decoder splits."""

import argparse
import json
import sys


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def block_ids(value):
    blocks = [int(block) for block in value.split(",")]
    if any(block < 0 for block in blocks):
        raise argparse.ArgumentTypeError("expected zero-based global block IDs")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("world-size", "tp", "pp", "cp", "micro-batch", "accumulation", "global-batch"):
        parser.add_argument("--" + name, type=positive, required=True)
    parser.add_argument("--ep", type=positive, help="expert parallel size, requires --etp")
    parser.add_argument("--etp", type=positive, help="expert tensor parallel size, requires --ep")
    parser.add_argument("--layers", type=positive, help="expected decoder depth")
    parser.add_argument("--stage-blocks", type=block_ids, nargs="+",
                        help="observed global block IDs per stage, e.g. 0,1 2,3,4")
    args = parser.parse_args()
    if (args.ep is None) != (args.etp is None):
        parser.error("supply --ep and --etp together")
    if (args.layers is None) != (args.stage_blocks is None):
        parser.error("supply --layers and --stage-blocks together")

    errors = []
    report = dict(errors=errors)
    dp, remainder = divmod(args.world_size, args.tp * args.pp * args.cp)
    if remainder:
        errors.append("world size must be divisible by TP * PP * CP")
    else:
        report["dp"] = dp
        report["computed_global_batch"] = args.micro_batch * args.accumulation * dp
        if report["computed_global_batch"] != args.global_batch:
            errors.append(f"computed global batch differs from requested {args.global_batch}")
    if args.ep and args.world_size % (args.etp * args.ep * args.pp):
        errors.append("world size must be divisible by ETP * EP * PP")

    if args.stage_blocks:
        if len(args.stage_blocks) != args.pp:
            errors.append("expected one block list per pipeline stage")
        offset = 0
        for stage, blocks in enumerate(args.stage_blocks):
            for local, actual in enumerate(blocks):
                expected = offset + local
                if actual != expected:
                    errors.append(f"stage {stage} local {local}: expected block {expected}, got {actual}")
            offset += len(blocks)
        if offset != args.layers:
            errors.append(f"expected {args.layers} blocks, got {offset}")

    print(json.dumps(report))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
