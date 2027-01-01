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


def metric_rows(limits, measured):
    """Keep each observed value beside its own bound, without float rounding."""
    measured = measured if isinstance(measured, dict) else {}
    rows = []
    for key, rule in (limits or {}).items():
        direction, bound = next(iter(rule.items()))
        value = measured.get(key)
        measured_value = str(value) if number(value) else None
        rows.append({"metric": key, "measured": measured_value, direction: str(bound),
                     "display": f"{key} = {measured_value or 'unavailable'} ({direction} {bound})"})
    return rows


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
    observed = target["config"]
    parity = parity if isinstance(parity, dict) else {}
    gaps = []
    differences = list(compare(observed, parity.get("config"), []))
    if differences or (training is not None and any(compare(training["config"], parity.get("config"), []))):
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
    misses = check_limits(target.get("limits"), parity.get("metrics"))
    gaps.extend(misses)
    # A second instance of the same decoder can match every number exactly.
    shared = parity.get("shared_model_code")
    if not isinstance(shared, list) or not all(map(label, shared)):
        gaps.append("list shared model computations in parity.shared_model_code, use [] only after review")
    elif shared:
        gaps.append("shared model computation limits this to a component comparison")
    coverage = parity.get("gradient_coverage")
    if coverage not in ("full", "sampled") or coverage != target.get("gradient_coverage", "full"):
        gaps.append("match parity.gradient_coverage to the pinned gradient comparison")
    samples = parity.get("sample_count")
    if coverage == "sampled":
        if not positive(samples):
            gaps.append("record the actual positive gradient sample_count")
        elif samples < target.get("min_gradient_samples", 1):
            gaps.append(f"gradient sample_count {samples} is below the pinned minimum "
                        f"{target['min_gradient_samples']}")
    elif coverage == "full" and samples is not None:
        gaps.append("sample_count conflicts with full gradient coverage, verify the comparison scope")
    gaps.extend(reference_gaps(target, parity))
    after = parity.get("after_updates")
    if (type(after) is not int or after < 0 or
            (training is not None and positive(training.get("updates")) and after > training["updates"])):
        gaps.append("record completed updates at this comparison, zero for the initial weights")
    elif training is not None and after != target.get("verify_after_updates", 0):
        gaps.append(f"repeat parity at completed update count {target.get('verify_after_updates', 0)}")
    if parity.get("revision") != revision:
        gaps.append("identify the tested revision")
    for field in ("independent", "outputs_ok", "gradients_ok"):
        if parity.get(field) is not True:
            gaps.append(f"missing or failed parity.{field}")
    return dict(gaps=gaps, parity_config_differences=differences, independent_parity=not gaps,
                limits_met=not misses, parity_after_updates=after, gradient_coverage=coverage, sample_count=samples,
                metric_checks=metric_rows(target.get("limits"), parity.get("metrics")))


def check_record(target, revision, record, *, initial_only):
    """Check the worker's comparison before any update or at a pinned replay point."""
    checked = check_parity(target, revision, record.get("parity"))
    if record.get("revision") != revision:
        checked["gaps"].append("worker result revision differs from the expected revision")
    after = checked["parity_after_updates"]
    if after == 0:
        if type(record.get("updates")) is not int or record["updates"] != 0:
            checked["gaps"].append("use the initial record captured before any optimizer updates (updates=0)")
    elif initial_only or after != target.get("verify_after_updates", 0):
        checked["gaps"].append("check the initial weights here, submit the later comparison with report")
    elif type(record.get("updates")) is not int or record["updates"] != after:
        checked["gaps"].append("record the completed updates of the replayed checkpoint")
    checked["independent_parity"] = not checked["gaps"]
    return checked


def parse_target(raw):
    target = parse_config(raw)
    requested = target.get("config")
    fields = ("model", "weights", "data", "trainable", "dtype", "backend", "layout")
    allowed = {"config", "updates", "limits", "reference", "verify_after_updates",
               "gradient_coverage", "min_gradient_samples"}
    if (set(target) - allowed
            or not positive(target.get("updates"))
            or not isinstance(requested, dict)
            or not all(label(requested.get(k)) for k in fields)
            or not all(positive(requested.get(k)) for k in ("blocks", "workers"))
            or requested["weights"] not in ("real", "synthetic", "random")
            or requested["data"] not in ("real", "synthetic")):
        raise ValueError("invalid target, check the required fields in the example")
    if requested["weights"] == "real" and not label(requested.get("checkpoint")):
        raise ValueError("pin config.checkpoint to a specific real checkpoint revision or digest")
    point = target.get("verify_after_updates", 0)
    if type(point) is not int or not 0 <= point <= target["updates"]:
        raise ValueError("verify_after_updates must be an integer between 0 and updates")
    if target.get("gradient_coverage", "full") not in ("full", "sampled"):
        raise ValueError("gradient_coverage must be full or sampled")
    if "min_gradient_samples" in target and (target.get("gradient_coverage") != "sampled"
                                              or not positive(target["min_gradient_samples"])):
        raise ValueError("min_gradient_samples requires sampled coverage and a positive integer")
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
            if key.endswith(".cosine") and "min" not in rule:
                raise ValueError(f"use a min for {key}")
            if key.endswith((".relative_l2", ".loss_abs_error")) and "max" not in rule:
                raise ValueError(f"use a max for {key}")
    return target


def validate_pin(target):
    """Check a new target before an expensive launch. Keep older journals readable."""
    if "limits" not in target:
        raise ValueError("pin output.* and gradient.* limits before the run, see assets/target.json")
    if "reference" not in target:
        raise ValueError("pin the reference before the run, see assets/target.json")
    if target["reference"]["kind"] == "upstream" and "sha256" not in target["reference"]:
        raise ValueError("pin reference.sha256 from the trusted upstream file before the run")


def check_step(target, revision, actual, framework, required=1):
    """Stop a proxy loop after its first update, before spending the whole run."""
    requested = target["config"]
    gaps = []
    if actual.get("revision") != revision:
        gaps.append("worker result revision differs from the expected revision")
    observed = actual.get("config")
    if not isinstance(observed, dict) or not observed:
        raise ValueError("missing effective worker config")
    differences = list(compare(requested, observed, []))
    if differences:
        gaps.append("effective configuration differs from target")
    shape = actual.get("shape")
    if (not isinstance(shape, list) or not shape or not all(map(positive, shape))
            or ("input_shape" in requested and any(compare(requested["input_shape"], shape, [])))):
        gaps.append("verify the observed training input_shape")

    calls = actual.get("framework_calls")
    native = observed_path(framework, calls) if framework in ("megatron", "swift") else None
    if native is False:
        if framework == "swift":
            gaps.append("record a Swift trainer training_step or train_step during an update, "
                        "calling compute_loss alone does not verify the Swift training path")
        else:
            gaps.append("record the megatron model, schedule or trainer invoked during an update")

    if type(actual.get("skipped")) is not int or actual["skipped"] != 0:
        gaps.append("check skipped updates")
    for check in ("finite", "parameters_updated", "logging_ok"):
        if actual.get(check) is not True:
            gaps.append(f"missing or failed {check}")
    if requested["weights"] == "real" and actual.get("strict_load") is not True:
        gaps.append("strict real checkpoint load unverified")
    if not positive(actual.get("updates")) or actual["updates"] < required:
        gaps.append(f"need at least {required} completed optimizer updates")
    fields = ("blocks", "weights", "trainable", "data")
    return dict(gaps=gaps, target_scope={key: requested[key] for key in fields},
                scope={key: observed.get(key) for key in fields}, config_differences=differences,
                updates_required=required, updates_completed=actual.get("updates"),
                native_step_observed=native)


def assess(target, actual, attempt, failure_step, framework):
    """Combine a worker summary, the earlier comparison and launcher evidence."""
    required = max(target["updates"], failure_step)
    result = check_step(target, attempt["revision"], actual, framework, required)
    gaps = result["gaps"]
    if not positive(actual.get("attempt")) or actual["attempt"] != attempt["id"]:
        gaps.append("result does not identify the selected attempt")
    exits = attempt.get("worker_exits")
    if (not isinstance(exits, list) or len(exits) != target["config"]["workers"]
            or any(type(code) is not int or code != 0 for code in exits)):
        gaps.append("record launcher exits for every worker with finish --worker-exits")
    elif "worker_exits" in actual and any(compare(exits, actual["worker_exits"], [])):
        gaps.append("result worker exits disagree with the launcher")
    result["initial_check_attempt"] = attempt.get("initial_check_attempt")
    if not result["initial_check_attempt"]:
        gaps.append("missing successful check-parity at the initial weights")
    parity = check_parity(target, attempt["revision"], actual.get("parity"), training=actual)
    gaps.extend(parity.pop("gaps"))
    result.update(parity)
    return result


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
    parser = argparse.ArgumentParser(description="Check a target, comparison or first update offline. "
                                     "Only the controller journal can assess the full run.", allow_abbrev=False)
    parser.add_argument("--stage", choices=("target", "parity", "step"), default="parity")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--revision", help="expected candidate code revision")
    parser.add_argument("--framework", choices=("megatron", "swift", "other"))
    args = parser.parse_args()
    try:
        target = parse_target(args.target.read_text(encoding="utf-8"))
        if args.stage == "target":
            validate_pin(target)
            print(json.dumps({"scope": "target_only", "gaps": []}))
            return 0
        if not label(args.revision) or not args.result:
            raise ValueError("provide --revision and --result")
        observed = read_config(args.result)
        if args.stage == "step":
            if not args.framework:
                raise ValueError("provide --framework for the training step")
            report = check_step(target, args.revision, observed, args.framework)
        else:
            report = check_record(target, args.revision, observed, initial_only=True)
    except (ValueError, OSError, RecursionError) as error:
        print(f"Cannot check {args.stage}: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"scope": args.stage + "_only", "gaps": report["gaps"]}))
    return int(bool(report["gaps"]))


if __name__ == "__main__":
    sys.exit(main())
