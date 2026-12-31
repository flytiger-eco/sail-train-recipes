"""Assess reported observations. These checks cannot authenticate a run."""

from compare_config import compare, parse_config, read_config


def positive(value):
    return type(value) is int and value > 0


def label(value):
    return isinstance(value, str) and bool(value.strip())


def parse_target(raw):
    target = parse_config(raw)
    requested = target.get("config")
    fields = ("model", "weights", "data", "trainable", "dtype", "backend", "layout")
    if (set(target) != {"config", "updates"} or not positive(target["updates"])
            or not isinstance(requested, dict)
            or not all(label(requested.get(k)) for k in fields)
            or not all(positive(requested.get(k)) for k in ("blocks", "workers"))
            or requested["weights"] not in ("real", "synthetic", "random")
            or requested["data"] not in ("real", "synthetic")):
        raise ValueError("invalid target, check the required fields in the example")
    return target


def assess(target, result_path, attempt, failure_step):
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

    exits = actual.get("worker_exits")
    if (not isinstance(exits, list) or len(exits) != requested["workers"]
            or any(type(code) is not int or code != 0 for code in exits)):
        gaps.append("need a clean exit for every requested worker")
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

    parity = actual.get("parity")
    parity_differences = list(compare(observed, parity.get("config"), [])) if isinstance(parity, dict) else []
    parity_ok = (isinstance(parity, dict) and parity.get("revision") == attempt["revision"]
                 and label(parity.get("reference")) and label(parity.get("tolerance"))
                 and parity.get("independent") is True
                 and parity.get("outputs_ok") is True and parity.get("gradients_ok") is True
                 and not parity_differences)
    if not parity_ok:
        gaps.append("need independent output and gradient checks on this revision and config")

    # Report the achieved scope even if the requested scope differs.
    fields = ("blocks", "weights", "trainable", "data")
    return dict(gaps=gaps, target_scope={key: requested[key] for key in fields},
                scope={key: observed.get(key) for key in fields}, config_differences=differences,
                updates_required=required, updates_completed=actual.get("updates"),
                independent_parity=parity_ok, parity_config_differences=parity_differences)


OOM_TESTS = {
    "load": "Isolate one shard, dequantization and distributed wrapping. Measure transient copies.",
    "forward": "Measure live scores, masks and gathers. Check the largest allocation against its shape.",
    "backward": "Separate saved activations, gradient buckets and recomputation temporaries.",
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
