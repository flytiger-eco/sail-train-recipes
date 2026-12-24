"""Check motion coverage and completion evidence from an instrumented WBC run."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value, field, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid {field}")
    return value


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for row in stream:
            yield json.loads(row)


def check_motion_ids(ids, pool):
    require(isinstance(ids, list), "Expected an array of motion IDs")
    require(all(type(i) is int and 0 <= i < pool for i in ids), "Invalid motion ID")


def coverage(run, audit):
    pool = count(audit["pool"], "pool", 1)
    matched = count(audit["matched"], "matched", 1)
    require(matched + count(audit["unpaired"], "unpaired") == pool,
            "Paired and unpaired counts do not sum to the index size")
    loaded = set()
    for batch, summary in zip(lines(run / "loads.jsonl"), audit["loads"], strict=True):
        ids = batch["ids"]
        check_motion_ids(ids, pool)
        require(ids and count(batch["unmatched"], "unmatched") == 0,
                "Empty load or unpaired input")
        require(summary["rows"] == len(ids) and summary["unique"] == len(set(ids))
                and summary["missing"] == 0, "Load summary mismatch")
        loaded.update(ids)
    require(0 < len(loaded) <= matched and len(loaded) == audit["distinct_loaded"],
            "Loaded clip count mismatch")

    started = False
    draws = 0
    used = set()
    for batch in lines(run / "draws.jsonl"):
        if batch == "train_start":
            require(not started, "Duplicate training marker")
            started = True
            continue
        check_motion_ids(batch, pool)
        if started:
            require(loaded.issuperset(batch), "Training drew an unloaded motion")
            draws += len(batch)
            used.update(batch)
    require(started and draws > 0, "Missing training marker or episode starts")
    require(draws == audit["episode_start_draws"] and len(used) == audit["distinct_drawn"],
            "Training draw counts disagree with the audit")
    return dict(indexed=pool, paired=matched, distinct_loaded=len(loaded),
                episode_starts=draws, distinct_sampled=len(used),
                percent_of_index=100 * len(used) / pool, all_paired_sampled=len(used) == matched)


def check_updates(path, first, last):
    with path.open(encoding="utf-8", newline="") as file:
        records = csv.DictReader(file)
        for step, row in zip(range(first + 1, last + 1), records, strict=True):
            require(int(row["step"]) == step, "Missing or reordered update")
            for key in ("steps_s", "seconds", "reward", "entropy", "episode_length",
                        "body_error", "anchor_error"):
                value = float(row[key])
                require(math.isfinite(value), f"Nonfinite {key}")
                if key in ("steps_s", "seconds"):
                    require(value > 0, f"Invalid {key}")
                if key in ("episode_length", "body_error", "anchor_error"):
                    require(value >= 0, f"Negative {key}")


def check_run(run, expected_updates=None):
    audit = json.loads((run / "audit.json").read_text(encoding="utf-8"))
    end = json.loads((run / "training-end.json").read_text(encoding="utf-8"))
    compare = json.loads((run / "compare.json").read_text(encoding="utf-8"))
    require(audit["task"] == "GEAR-SONIC", "Unexpected task")
    require((run / "rc").read_text().strip() == "0" and audit["normal_shutdown"] is True
            and end["normal_shutdown_complete"] is True, "No proof of normal shutdown")
    first = count(audit["checkpoint_from"], "initial step")
    last = count(audit["checkpoint_to"], "final step")
    updates = count(audit["updates"], "updates", 1)
    require(expected_updates is None or expected_updates == updates, "Unexpected update count")
    require(first == compare["from"] and last == compare["to"] == end["global_step"]
            and last - first == updates, "Inconsistent checkpoint range")
    check_updates(run / "updates.csv", first, last)
    for key in ("policy", "value"):
        weight = compare[key + "_state_dict"]
        require(weight == audit["weights"][key], f"Inconsistent {key} comparison")
        require(count(weight["matrices"], "matrices") >= count(weight["changed"], "changed", 1)
                and math.isfinite(weight["max"]) and weight["max"] > 0,
                f"Missing or invalid {key} change")
    old, new = audit["bins"]
    restored = audit["sampling_restored"]
    for size, stats in zip((old, new), compare["sampling_bins"], strict=True):
        count(size, "sampler bins", 1)
        require(len(stats) == 2 and dict(stats) == {
            "adp_samp_num_episodes": [size], "adp_samp_num_failures": [size]
        }, "Sampler dimensions disagree with the comparison")
    require(type(restored) is bool and (not restored or old == new),
            "Inconsistent sampler restoration claim")
    return dict(**coverage(run, audit), updates=updates, normal_shutdown=True,
                sampler_restored=restored, kit_error_lines=count(audit["kit_error_lines"], "Kit errors"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--expected-updates", type=int)
    parser.add_argument("--require-all-paired", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = check_run(args.run, args.expected_updates)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, csv.Error) as error:
        print(f"Invalid WBC evidence: {error}", file=sys.stderr)
        return 1
    report["passed"] = not args.require_all_paired or report["all_paired_sampled"]
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
