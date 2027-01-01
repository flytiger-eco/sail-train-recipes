"""Check fixed-batch Megatron arithmetic and optional contiguous decoder splits."""

import argparse
import json
from pathlib import Path
import sys

from compare_config import read_config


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


def check_constraints(path, stages, depth):
    """Check only dependencies derived from the model, never infer them from PP."""
    rules = read_config(path)
    allowed = {"first_stage", "same_stage", "stage_sizes"}
    if rules.keys() - allowed:
        raise ValueError("unknown layout constraint")
    for field, entries in rules.items():
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{field} must be a nonempty list")
    sizes = rules.get("stage_sizes")
    if sizes and (any(type(n) is not int or n <= 0 for n in sizes)
                  or len(sizes) != len(stages) or sum(sizes) != depth):
        raise ValueError("stage_sizes must give positive sizes covering the expected depth")

    owner = {block: stage for stage, blocks in enumerate(stages) for block in blocks}

    def stage_of(block):
        if type(block) is not int or not 0 <= block < depth:
            raise ValueError("constraint references an invalid global block ID")
        return owner[block]

    errors = []
    if sizes and sizes != list(map(len, stages)):
        errors.append("observed stage sizes differ from the intended partition")
    for block in rules.get("first_stage", []):
        if stage_of(block) != 0:
            errors.append(f"block {block} requires inputs on the first stage")
    for pair in rules.get("same_stage", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("same_stage requires pairs of global block IDs")
        source, consumer = pair
        if stage_of(source) != stage_of(consumer):
            errors.append(f"block {consumer} needs block {source} on the same stage")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("world-size", "tp", "pp", "cp", "micro-batch", "accumulation", "global-batch"):
        parser.add_argument("--" + name, type=positive, required=True)
    parser.add_argument("--ep", type=positive, help="expert parallel size, requires --etp")
    parser.add_argument("--etp", type=positive, help="expert tensor parallel size, requires --ep")
    parser.add_argument("--layers", type=positive, help="expected decoder depth")
    parser.add_argument("--stage-blocks", type=block_ids, nargs="+",
                        help="observed global block IDs per stage, e.g. 0,1 2,3,4")
    parser.add_argument("--constraints", type=Path,
                        help="model-derived first_stage, same_stage or stage_sizes JSON")
    args = parser.parse_args()
    if (args.ep is None) != (args.etp is None):
        parser.error("supply --ep and --etp together")
    if (args.layers is None) != (args.stage_blocks is None):
        parser.error("supply --layers and --stage-blocks together")
    if args.constraints and not args.stage_blocks:
        parser.error("--constraints requires --layers and --stage-blocks")

    errors = []
    report = dict(errors=errors, model_constraints="not_checked")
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
        previous_errors = len(errors)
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
        if args.constraints and len(errors) == previous_errors:
            try:
                violations = check_constraints(args.constraints, args.stage_blocks, args.layers)
            except (ValueError, OSError, RecursionError) as error:
                parser.error(str(error))
            errors.extend(violations)
            report["model_constraints"] = "violated" if violations else "supplied_rules_passed"

    print(json.dumps(report))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
