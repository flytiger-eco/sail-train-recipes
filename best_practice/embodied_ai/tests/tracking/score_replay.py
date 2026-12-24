"""Check first-episode motion tracking from a common replay evaluator."""

import argparse
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


CONTEXT = ("foot_friction", "base_com", "encoder_bias", "actor_obs")
ERRORS = ("body_m", "joint_l2_rad", "anchor_m")


def _read_trace(path, horizon, starts):
    with np.load(path, allow_pickle=False) as trace:
        errors, hits, steps = (trace[key] for key in ("errors", "success", "steps"))
        if errors.shape != (horizon, starts, 3) or errors.dtype.kind != "f":
            raise ValueError(f"{path.name}: invalid error array")
        if hits.shape != (starts,) or hits.dtype.kind != "b":
            raise ValueError(f"{path.name}: expected boolean successes")
        if steps.shape != (starts,) or steps.dtype.kind not in "iu" or np.any((steps < 1) | (steps > horizon)):
            raise ValueError(f"{path.name}: invalid lengths")
        if np.any(steps[hits] != horizon):
            raise ValueError(f"{path.name}: early termination marked successful")
        valid = np.arange(horizon)[:, None] < steps
        if not np.isfinite(errors[valid]).all() or (errors[valid] < 0).any():
            raise ValueError(f"{path.name}: invalid active sample")
        if not np.isnan(errors[~valid]).all():
            raise ValueError(f"{path.name}: expected NaN padding after first episode")
        if "position" in trace:
            p = trace["position"]
            if p.ndim != 4 or p.shape[1:] != (starts, 2, 3) or not steps.max() <= len(p) <= horizon:
                raise ValueError(f"{path.name}: invalid anchor positions")
            active = valid[:len(p)]
            distance = np.linalg.norm(p[active][:, 0] - p[active][:, 1], axis=-1)
            if not np.allclose(distance, errors[:len(p), :, 2][active], atol=1e-5, rtol=1e-5):
                raise ValueError(f"{path.name}: inconsistent anchor distances")
    return errors, hits, steps


def _read_log(path, seeds, traces, dt):
    lines = path.read_text().splitlines()
    if lines.count("STRICT_RELOAD_OK") != 1:
        raise ValueError(f"{path.name}: expected a single strict reload confirmation")
    records = [json.loads(line[9:]) for line in lines if line.startswith("COMPLETE ")]
    if [r["seed"] for r in records] != list(seeds):
        raise ValueError(f"{path.name}: missing, reordered or repeated seeds")
    hashes = []
    for r, (_, hits, steps) in zip(records, traces):
        if r["step"] != steps.tolist() or r["success"] != int(hits.sum()):
            raise ValueError(f"{path.name}: episode records disagree")
        if not math.isclose(r["dt"], dt, abs_tol=1e-8, rel_tol=0):
            raise ValueError(f"{path.name}: unexpected simulation time step")
        if set(r["context"]) != set(CONTEXT):
            raise ValueError(f"{path.name}: unknown or missing context")
        fields = dict(initial=r["initial"], **r["context"])
        if any(not re.fullmatch("[0-9a-f]{64}", v) for v in fields.values()):
            raise ValueError(f"{path.name}: invalid initial state digest")
        hashes.append(fields)
    return hashes


def _means(errors, lengths):
    # Each episode has equal weight, even if one terminates earlier.
    valid = np.arange(len(errors))[:, None] < lengths
    sums = np.where(valid[..., None], errors, 0).sum(axis=0, dtype=np.float64)
    return dict(zip(ERRORS, (sums / lengths[:, None]).mean(axis=0).tolist()))


def _summary(traces, dt):
    errors = np.concatenate([t[0] for t in traces], axis=1)
    hits, steps = (np.concatenate([t[k] for t in traces]) for k in (1, 2))
    end = errors[-1, steps == len(errors), 2].astype(float)
    stats = dict(starts=len(hits), success=int(hits.sum()), mean_seconds=float(steps.mean() * dt),
                 success_by_seed=[int(t[1].sum()) for t in traces], own_window=_means(errors, steps),
                 first_anchor_mean_m=float(errors[0, :, 2].mean(dtype=float)),
                 last_active=len(end), last_anchor_mean_m=float(end.mean()) if end.size else None,
                 last_anchor_p95_m=float(np.percentile(end, 95)) if end.size else None)
    return stats, errors, hits, steps


def score(folder, split, candidate="candidate", seeds=(42, 1337, 2026), horizon=498, starts=64,
          dt=0.02, descriptive_only=False, max_last_anchor_m=None):
    if split not in ("seen", "held") or candidate == "baseline" or not re.fullmatch(r"[\w-]+", candidate):
        raise ValueError("invalid split or candidate")
    if not seeds or len(set(seeds)) != len(seeds) or min(horizon, starts) < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("invalid protocol")
    if max_last_anchor_m is not None and (not math.isfinite(max_last_anchor_m) or max_last_anchor_m < 0):
        raise ValueError("invalid distance limit")
    result = dict(split=split, seeds=list(seeds), dt=dt, horizon=horizon, matched=None, failures=[])
    runs, logs = {}, {}
    for key, tag in (("baseline", "baseline"), ("candidate", candidate)):
        prefix = f"{split}-{tag}"
        traces = [_read_trace(folder / f"{prefix}-{s}.npz", horizon, starts) for s in seeds]
        if not descriptive_only:
            logs[key] = _read_log(folder / f"{prefix}.log", seeds, traces, dt)
        result[key], *runs[key] = _summary(traces, dt)

    if max_last_anchor_m is not None:
        result["max_last_anchor_m"] = max_last_anchor_m
        last = result["candidate"]["last_anchor_mean_m"]
        if last is None or last > max_last_anchor_m:
            result["failures"].append("candidate_last_anchor_mean")
    if descriptive_only:
        return result
    mismatch = {str(s): [k for k in a if a[k] != b[k]]
                for s, a, b in zip(seeds, logs["baseline"], logs["candidate"]) if a != b}
    result.update(matched=not mismatch, mismatched_fields=mismatch)
    if mismatch:
        result["failures"].append("unmatched_inputs")
        return result
    _, bs, bd = runs["baseline"]
    _, cs, cd = runs["candidate"]
    support = np.minimum(bd, cd)
    result.update(both_finish=int((bs & cs).sum()), only_baseline=int((bs & ~cs).sum()),
                  only_candidate=int((cs & ~bs).sum()), neither_finish=int((~bs & ~cs).sum()),
                  common_pre_action_states=int(support.sum()))
    for key in runs:
        result[key]["common_window"] = _means(runs[key][0], support)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=("seen", "held"), required=True)
    parser.add_argument("--candidate", default="candidate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--horizon", type=int, default=498)
    parser.add_argument("--starts", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--descriptive-only", action="store_true", help="skip logs and suppress paired results")
    parser.add_argument("--max-last-anchor-m", type=float, help="limit candidate mean at the last pre-action sample")
    try:
        result = score(**vars(parser.parse_args(argv)))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, BadZipFile, KeyError, EOFError, TypeError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
