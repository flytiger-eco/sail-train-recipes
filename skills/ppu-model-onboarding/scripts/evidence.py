"""Assess reported observations. These checks cannot authenticate a run."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

from compare_config import compare, parse_config, read_config
from training_checks import observed_path


def positive(value):
    return type(value) is int and value > 0


def label(value):
    return isinstance(value, str) and bool(value.strip())


def number(value):
    return type(value) is int or (isinstance(value, Decimal) and value.is_finite())


def valid_metric(key, value):
    if not number(value):
        return False
    if key.endswith(".cosine"):
        return -1 <= value <= 1
    if key.endswith((".relative_l2", ".loss_abs_error")):
        return value >= 0
    return True


def check_limits(limits, measured):
    """Evaluate observed metrics against the original, predeclared bounds."""
    if not limits:
        return ["pin output and gradient limits before the comparison"]
    gaps = []
    if isinstance(measured, dict):
        for key, value in measured.items():
            if key.endswith((".cosine", ".relative_l2", ".loss_abs_error")) and not valid_metric(key, value):
                gaps.append(f"invalid metric value for {key}, verify the reduction before comparison")
    for key, rule in limits.items():
        value = measured.get(key) if isinstance(measured, dict) else None
        if not number(value):
            gaps.append(f"missing measured parity metric: {key}")
        elif ("min" in rule and value < rule["min"]) or ("max" in rule and value > rule["max"]):
            direction, bound = next(iter(rule.items()))
            gaps.append(f"outside pinned parity limit: {key} measured {value}, {direction} {bound}")
    return gaps


def precision(value):
    if not label(value):
        return None
    name = value.lower().strip().removeprefix("torch.")
    return {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}.get(name, name)


def reference_gaps(target, parity):
    reference = target.get("reference")
    if not reference or reference["id"] != parity.get("reference"):
        return ["use the reference pinned before comparison"]
    if reference["kind"] == "upstream":
        if not reference.get("sha256") or reference["sha256"] != parity.get("loaded_sha256"):
            return ["verify the loaded upstream implementation against the pinned reference.sha256"]
        return []
    if reference["kind"] != "custom":
        return []
    control = parity.get("control")
    if isinstance(control, dict) and label(control.get("change")):
        key, value = control.get("metric"), control.get("value")
        rule = target.get("limits", {}).get(key) if label(key) else None
        if rule and valid_metric(key, value) and check_limits({key: rule}, {key: value}):
            return []
    return ["show that a deliberate candidate change fails a pinned metric against the custom reference"]


def check_parity(target, revision, parity, *, training=None):
    """Check the candidate against the pinned goal or a completed training run."""
    observed = target["config"] if training is None else training["config"]
    parity = parity if isinstance(parity, dict) else {}
    gaps = []
    differences = list(compare(observed, parity.get("config"), []))
    if differences:
        gaps.append("parity configuration differs from the expected model path")
    shape = parity.get("shape")
    if not isinstance(shape, list) or not shape or not all(map(positive, shape)):
        gaps.append("record the actual parity input shape")
    if training is not None and any(compare(shape, training.get("shape"), [])):
        gaps.append("match the recorded training and parity input shapes")
    if "input_shape" in observed and any(compare(observed["input_shape"], shape, [])):
        gaps.append("parity input shape differs from configured input_shape")
    for field in ("output_dtype", "gradient_dtype"):
        if not precision(observed.get("dtype")) or precision(parity.get(field)) != precision(observed["dtype"]):
            gaps.append(f"verify {field} with the candidate running at training precision")
    gaps.extend(check_limits(target.get("limits"), parity.get("metrics")))
    gaps.extend(reference_gaps(target, parity))
    after = parity.get("after_updates")
    if (type(after) is not int or after < 0 or
            (training is not None and positive(training.get("updates")) and after > training["updates"])):
        gaps.append("record completed updates at this comparison, zero for the initial weights")
    if parity.get("revision") != revision:
        gaps.append("identify the tested revision")
    for field in ("independent", "outputs_ok", "gradients_ok"):
        if parity.get(field) is not True:
            gaps.append(f"missing or failed parity.{field}")
    return dict(gaps=gaps, parity_config_differences=differences, independent_parity=not gaps,
                parity_after_updates=after)


def parse_target(raw):
    target = parse_config(raw)
    requested = target.get("config")
    fields = ("model", "weights", "data", "trainable", "dtype", "backend", "layout")
    if (set(target) - {"config", "updates", "limits", "reference"} or not positive(target.get("updates"))
            or not isinstance(requested, dict)
            or not all(label(requested.get(k)) for k in fields)
            or not all(positive(requested.get(k)) for k in ("blocks", "workers"))
            or requested["weights"] not in ("real", "synthetic", "random")
            or requested["data"] not in ("real", "synthetic")):
        raise ValueError("invalid target, check the required fields in the example")
    if "reference" in target:
        ref = target["reference"]
        if (not isinstance(ref, dict) or not label(ref.get("id"))
                or ref.get("kind") not in ("upstream", "golden", "custom")
                or set(ref) - {"kind", "id", "sha256"}):
            raise ValueError("pin a reference id and kind (upstream, golden or custom)")
        if "sha256" in ref and (ref["kind"] != "upstream" or not isinstance(ref["sha256"], str)
                                or not re.fullmatch("[0-9a-f]{64}", ref["sha256"])):
            raise ValueError("expected a lowercase SHA-256 digest for an upstream reference")
    shape = requested.get("input_shape")
    if "input_shape" in requested and not (isinstance(shape, list) and shape and all(map(positive, shape))):
        raise ValueError("input_shape must be a nonempty list of positive integers")
    if "limits" in target:
        limits = target["limits"]
        if not isinstance(limits, dict) or not all(
                any(key.startswith(prefix) and label(key[len(prefix):]) for key in limits)
                for prefix in ("output.", "gradient.")):
            raise ValueError("include output.* and gradient.* metric bounds")
        for key, rule in limits.items():
            if (not label(key) or not isinstance(rule, dict) or set(rule) not in ({"min"}, {"max"})
                    or not valid_metric(key, next(iter(rule.values())))):
                raise ValueError("each metric needs one numeric min or max bound")
    return target


def assess(target, result_path, attempt, failure_step, framework):
    """Keep the requested scope, observed run and independent comparison separate."""
    requested = target["config"]
    actual = read_config(result_path)
    gaps = []
    if (not positive(actual.get("attempt")) or actual["attempt"] != attempt["id"]
            or actual.get("revision") != attempt["revision"]):
        gaps.append("result does not identify the selected attempt and code revision")
    observed = actual.get("config")
    if not isinstance(observed, dict) or not observed:
        raise ValueError("missing effective worker config")
    differences = list(compare(requested, observed, []))
    if differences:
        gaps.append("effective configuration differs from target")

    calls = actual.get("framework_calls")
    if framework in ("megatron", "swift") and not observed_path(framework, calls):
        if framework == "swift":
            gaps.append("record a Swift trainer training_step or train_step during an update, "
                        "calling compute_loss alone does not verify the Swift training path")
        else:
            gaps.append("record the megatron model, schedule or trainer invoked during an update")

    exits = attempt.get("worker_exits")
    if (not isinstance(exits, list) or len(exits) != requested["workers"]
            or any(type(code) is not int or code != 0 for code in exits)):
        gaps.append("record launcher exits for every worker with finish --worker-exits")
    elif "worker_exits" in actual and any(compare(exits, actual["worker_exits"], [])):
        gaps.append("result worker exits disagree with the launcher")
    if type(actual.get("skipped")) is not int or actual["skipped"] != 0:
        gaps.append("check skipped updates")
    for check in ("finite", "parameters_updated", "logging_ok"):
        if actual.get(check) is not True:
            gaps.append(f"missing or failed {check}")
    if requested["weights"] == "real" and actual.get("strict_load") is not True:
        gaps.append("strict real checkpoint load unverified")
    required = max(target["updates"], failure_step)
    if not positive(actual.get("updates")) or actual["updates"] < required:
        gaps.append(f"need at least {required} completed optimizer updates")

    parity = check_parity(target, attempt["revision"], actual.get("parity"), training=actual)
    gaps.extend(parity.pop("gaps"))

    # Report the achieved scope even if the requested scope differs.
    fields = ("blocks", "weights", "trainable", "data")
    return dict(gaps=gaps, target_scope={key: requested[key] for key in fields},
                scope={key: observed.get(key) for key in fields}, config_differences=differences,
                updates_required=required, updates_completed=actual.get("updates"),
                **parity)


OOM_TESTS = {
    "load": "Isolate one shard, dequantization and distributed wrapping. Measure transient copies.",
    "forward": "Measure live scores, masks and gathers. Check the largest allocation against its shape.",
    "backward": ("Compare the failed allocation with full gathered parameters and dense gradients "
                 "before reduce-scatter. Separate saved activations, buckets and recomputation temporaries."),
    "optimizer": "Check lazy moments, master copies and sharding at the first update.",
}


def memory_plan(phase):
    tests = [OOM_TESTS[phase],
             "Check legal sharding and the heaviest rank. Keep global batch and precision fixed."]
    if phase in ("forward", "backward"):
        tests.extend([
            "Test supported recomputation with the actual packing and auxiliary layers.",
            "If the temporary persists and query rows are independent, checkpoint query chunks "
            "with full key context. Check masks, positions, gradients and a short tail at this size.",
        ])
    tests.extend([
        "If supported, check host headroom and test offload with update parity.",
        "Obtain permission before freezing parameters, truncating depth or changing the target.",
    ])
    return tests


def main():
    parser = argparse.ArgumentParser(description="Check a worker's parity record against a frozen "
                                     "target without accessing the controller journal.")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="expected candidate code revision")
    args = parser.parse_args()
    try:
        if not label(args.revision):
            raise ValueError("provide an expected revision")
        target = parse_target(args.target.read_text(encoding="utf-8"))
        observed = read_config(args.result)
        report = check_parity(target, args.revision, observed.get("parity"))
        if observed.get("revision") != args.revision:
            report["gaps"].append("worker result revision differs from the expected revision")
    except (ValueError, OSError, RecursionError) as error:
        print(f"Cannot check worker parity: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"scope": "parity_only", "gaps": report["gaps"]}))
    return int(bool(report["gaps"]))


if __name__ == "__main__":
    sys.exit(main())
