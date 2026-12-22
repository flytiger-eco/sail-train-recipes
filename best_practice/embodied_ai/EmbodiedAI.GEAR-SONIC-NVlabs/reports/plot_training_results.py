#!/usr/bin/env python3
"""Plot included historical measurements; no PPU, original workspace or weights needed."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = [
    ("mean_reward", "Mean reward"),
    ("mean_length", "Mean episode length (steps)"),
    ("body_pos_err_m", "Body position error (m)"),
    ("anchor_pos_err_m", "Anchor position error (m)"),
    ("adp_failure_mean", "Recorded ADP failure mean"),
    ("timeout_frac", "Timeout fraction"),
]
PERF = [
    ("steps_per_s", "Logged steps per second"),
    ("collection_s", "Collection time (s)"),
    ("learning_s", "Learning time (s)"),
    ("iteration_time_s", "Iteration time (s)"),
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_data():
    summary = json.loads(gzip.decompress((HERE / "training-results.json.gz").read_bytes()))
    if not summary["historical_only"] or summary["current_recipe_training_verified"]:
        raise ValueError("Historical records must not certify the current recipe")
    data = {}
    for run in summary["runs"]:
        seed = run["seed"]
        data[seed] = {}
        for kind, keys in (("metrics", METRICS), ("perf", PERF)):
            artifact = run["artifacts"][kind]
            path = HERE / (artifact["file"] + ".gz")
            if path.parent != HERE:
                raise ValueError("Artifact must be a local report file")
            raw = gzip.decompress(path.read_bytes())
            if sha(raw) != artifact["sha256"] or len(raw) != artifact["bytes"]:
                raise ValueError(f"Historical artifact identity mismatch: {path.name}")
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
            if reader.fieldnames != ["iteration", *[key for key, _ in keys]]:
                raise ValueError(f"Unexpected CSV columns: {path.name}")
            rows = list(reader)
            iterations = [int(row["iteration"]) for row in rows]
            if iterations != list(range(41551, 43551)) or len(rows) != run["rows"]:
                raise ValueError(f"Missing, repeated or reordered iterations: {path.name}")
            columns = {key: [float(row[key]) for row in rows] for key, _ in keys}
            for key, values in columns.items():
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(f"Nonfinite values: {path.name}/{key}")
                windows = {"first_100": values[:100], "last_100": values[-100:],
                           "all_2000": values}
                for window, selected in windows.items():
                    actual = sum(selected) / len(selected)
                    expected = run["window_means"][key][window]
                    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError(f"Summary mean mismatch: {seed}/{key}/{window}")
            data[seed][kind] = {"iteration": iterations, **columns}
    if set(data) != {1337, 2026}:
        raise ValueError("Expected exactly two historical seed runs")
    return summary, data


def trailing_mean(values, width=100):
    return [sum(values[max(0, i + 1 - width):i + 1]) / min(i + 1, width)
            for i in range(len(values))]


def draw(data, kind, keys, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(len(keys) // 2, 2, figsize=(13, 3.3 * (len(keys) // 2)))
    for ax, (key, label) in zip(axes.flat, keys):
        for seed, color in ((1337, "#2166ac"), (2026, "#b35806")):
            columns = data[seed][kind]
            x, y = columns["iteration"], columns[key]
            ax.plot(x, y, color=color, alpha=0.18, linewidth=0.6)
            ax.plot(x, trailing_mean(y), color=color, linewidth=1.5,
                    label=f"Seed {seed}: trailing 100 iterations")
        ax.set_xlabel("Absolute training iteration")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("GEAR-SONIC historical continuation: 4096 environments, plane terrain\n"
                 "2000 additional iterations; not current-recipe acceptance", fontsize=13)
    fig.text(0.5, 0.012, "Pale: all raw samples. Dark: trailing means. No samples excluded. "
             "Cross-card verdict: FAIL.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150,
                metadata={"Software": "GEAR-SONIC historical measurement plot"})
    plt.close(fig)
    with output.open("xb") as file:
        file.write(buffer.getvalue())
    return {"file": output.name, "sha256": sha(buffer.getvalue()), "bytes": buffer.tell()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE,
                        help="Existing output directory; existing assets are never overwritten")
    args = parser.parse_args()
    outputs = [args.output_dir / name for name in
               ("training-metrics.png", "training-performance.png", "visualization-assets.json")]
    if not args.output_dir.is_dir() or any(path.exists() for path in outputs):
        raise RuntimeError("Use an existing directory without previous visualization assets")
    summary, data = read_data()
    assets = [draw(data, "metrics", METRICS, outputs[0]),
              draw(data, "perf", PERF, outputs[1])]
    sources = [{"file": "training-results.json.gz", "sha256": sha((HERE / "training-results.json.gz").read_bytes())},
               {"file": Path(__file__).name, "sha256": sha(Path(__file__).read_bytes())}]
    for run in summary["runs"]:
        for item in run["artifacts"].values():
            filename = item["file"] + ".gz"
            stored = (HERE / filename).read_bytes()
            sources.append({"file": filename, "sha256": sha(stored), "bytes": len(stored)})
    manifest = {"schema_version": 1, "historical_only": True,
                "generator": Path(__file__).name, "samples_per_seed": 2000,
                "smoothing": "Trailing mean, up to 100 iterations; raw samples also shown",
                "sources": sources, "assets": assets,
                "limitations": ["No robot screenshots or trajectories were recorded in these CSVs",
                                "Not a held-out motion evaluation or evidence of convergence",
                                "Performance columns are logged measurements, not end-to-end speedup"]}
    with outputs[2].open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print("Verified and plotted all historical samples; current runtime remains unverified")


if __name__ == "__main__":
    main()
