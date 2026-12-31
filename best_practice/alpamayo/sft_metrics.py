"""Summarize one log per run, using Docker timestamps and HF Trainer state."""
import argparse
import datetime
import json
import math
from pathlib import Path
import statistics


def summarize(state, lines, batch):
    steps = state["global_step"]
    history = state["log_history"]
    train = [r for r in history if "loss" in r]
    if batch < 1 or steps < 3 or [r["step"] for r in train] != list(range(1, steps + 1)):
        raise ValueError("Use a positive global batch and log every step of a fresh run (at least three)")
    seconds = []
    previous = None
    count = 0
    for line in lines:
        timestamp, _, msg = line.partition(" ")
        if msg.startswith("{'eval_loss':"):
            previous = None
        if not msg.startswith("{'loss':"):
            continue
        # Docker uses RFC3339Nano. Python before 3.11 accepts six fractional digits.
        if timestamp.endswith("Z") and "." in timestamp:
            timestamp = timestamp[:-1][:26].ljust(26, "0") + "Z"
        current = datetime.datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if previous is not None:
            delta = (current - previous).total_seconds()
            if delta <= 0:
                raise ValueError("Non-increasing log timestamps")
            seconds.append(delta)
        previous = current
        count += 1
    if count != steps or not seconds:
        raise ValueError("Expected one timestamped console loss per update and consecutive training logs")
    loss = [float(r["loss"]) for r in train]
    validation = {r["step"]: float(r["eval_loss"]) for r in history if "eval_loss" in r}
    components = {r["step"]: {k: float(r[k]) for k in ("eval_vlm_ce", "eval_expert_diffusion") if k in r}
                  for r in history if "eval_vlm_ce" in r or "eval_expert_diffusion" in r}
    if not all(math.isfinite(x) for x in loss + list(validation.values())):
        raise ValueError("Non-finite loss")
    median = statistics.median(seconds)
    return dict(steps=steps, batch=batch, loss=loss, eval_loss=validation,
                eval_components=components, intervals_seconds=seconds,
                timed_intervals=len(seconds), median_seconds=median,
                samples_per_second=batch / median,
                aggregate_samples_per_second=batch * len(seconds) / sum(seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--global-batch", type=int, required=True)
    args = parser.parse_args()
    with args.log.open() as stream:
        print(json.dumps(summarize(json.loads(args.state.read_text()), stream, args.global_batch), indent=2))
