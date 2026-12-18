#!/usr/bin/env python3
"""Generate traceable plots from historical logs or bundled JSON without training."""
import argparse
import hashlib
import gzip
import json
import math
import re
from pathlib import Path
from statistics import mean, pstdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAME = "EmbodiedAI.SuperMimic-HybridRobotics"
METRICS = [
    "Policy/reward", "Mean reward", "Mean episode length", "Loss/state",
    "Loss/joint_vel", "Policy/grad_norm", "Metrics/motion/error_body_pos",
    "Metrics/motion/error_joint_pos", "Steps per second",
]
CROSS_METRICS = [
    "Loss/state", "Train/mean_reward", "Train/mean_episode_length", "Policy/reward",
]
PERF_METRICS = [
    "Perf/total_fps", "Perf/collection_time", "Perf/wm_learning_time",
    "Perf/policy_learning_time",
]
COLORS = {"M890": "#2878b5", "baseline": "#f28e2b"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HEADER = re.compile(r"Learning iteration (\d+)/(\d+)")
FIELD = re.compile(r"^\s*([^:]+):\s*(\S+)\s*$")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(values):
    assert values and all(math.isfinite(v) for v in values)
    return {"count": len(values), "mean": mean(values), "std": pstdev(values),
            "min": min(values), "max": max(values)}


def extract_runs(folder, side, seeds):
    """Read original per-seed captures and verify their archived checksums."""
    checksums = {line.split()[1]: line.split()[0]
                 for line in (folder / "SHA256SUMS").read_text().splitlines() if line.strip()}
    runs, sources = {}, {}
    for seed in seeds:
        # Resolve the original capture name from its checksum manifest.
        pattern = re.compile(rf"protocol_f_s{seed}/env_f_precision_([A-Za-z0-9_-]+)_s{seed}\.json")
        candidates = [m for name in checksums if (m := pattern.fullmatch(name))
                      and (m[1] == "890") == (side == "M890")]
        if len(candidates) != 1:
            raise ValueError(f"Expected one capture for {side} seed {seed}")
        relative, label = candidates[0][0], candidates[0][1]
        path = folder / relative
        digest = fingerprint(path)
        assert digest == checksums[relative], (side, seed, "archived checksum mismatch")
        raw = json.loads(path.read_text())
        config = raw["config"]
        assert raw["schema"] == "env_f_precision_v1" and raw["meta"]["side"] == label
        assert raw["run"]["completed"] and raw["run"]["n_log_rows"] == 30
        assert config["task_id"] == "SuperMimic-GenCoord-G1"
        assert config["seed"] == int(seed) == raw["input_closure"]["env_seed_effective"]
        assert (config["num_envs"], config["max_iterations"], config["log_interval"]) == (1024, 300, 10)
        assert config["dynamo_off"] and raw["meta"]["env_vars"]["TORCHDYNAMO_DISABLE"] == "1"
        assert config["motion_file_sha256"] == "eb284975e69a2d56febf78bee874002c259c9dee950c2edc99e74f7d6beb1e6e"
        records = []
        for index, entry in enumerate(raw["log_rows"]):
            assert entry["log_it"] == index and "capture_error" not in entry
            metrics = {key: value for key, value in entry["row"].items()
                       if key in CROSS_METRICS + PERF_METRICS + ["Policy/grad_norm"]}
            assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in metrics.values())
            assert all(key in metrics for key in PERF_METRICS)
            logged_seconds = sum(metrics[key] for key in PERF_METRICS[1:])
            collected_steps = 1024 if index == 0 else 1024 * config["log_interval"]
            assert metrics["Perf/total_fps"] == int(collected_steps / (logged_seconds + 1e-6))
            records.append({"iteration": index * config["log_interval"], "metrics": metrics})
        runner_config = dict(config["runner_cfg"])
        runner_config.pop("run_name")
        runs[seed] = {"records": records, "wall_seconds": raw["run"]["wall_seconds"],
                      "runner_config": runner_config,
                      "steady": {key: mean(r["metrics"][key] for r in records[15:] if key in r["metrics"])
                                 for key in CROSS_METRICS},
                      "performance": {key: statistics([r["metrics"][key] for r in records[15:]])
                                      for key in PERF_METRICS}}
        alias = "890" if side == "M890" else "baseline"
        sources[seed] = {"source_id": f"protocol_f_s{seed}/env_f_precision_{alias}_s{seed}.json",
                         "sha256": digest}
    return runs, sources


def extract(log_path, requirements_path, summary_path, m890_runs, baseline_runs):
    text = ANSI.sub("", log_path.read_text())
    starts = re.findall(r"Starting training loop for (\d+) iterations", text)
    assert len(starts) == 1
    iterations = int(starts[0])
    records, current = [], None
    for line in text.splitlines():
        header = HEADER.search(line)
        if header:
            if current is not None:
                records.append(current)
            current = {"log_index": int(header[1]), "log_total": int(header[2]), "metrics": {}}
        elif current is not None:
            field = FIELD.match(line)
            if field:
                key, value = field.groups()
                key = key.strip()
                if key in METRICS or key == "Total steps":
                    current["metrics"][key] = float(value)
                elif key == "Time elapsed":
                    current["time_elapsed"] = value
    if current is not None:
        records.append(current)
    assert len(records) == records[0]["log_total"]
    assert [r["log_index"] for r in records] == list(range(len(records)))
    assert len(records) == 500 and iterations == len(records) * 10
    interval = iterations // len(records)
    # Derive the environment count from the first sample, not manually entered historical parameters.
    envs = int(records[0]["metrics"]["Total steps"])
    assert envs == 4096
    assert set(re.findall(r"Run name:\s*(\S+)", text)) == {f"g1_{envs}_{iterations}"}
    for record in records:
        record["iteration"] = record.pop("log_index") * interval
        record.pop("log_total")
        assert all(math.isfinite(v) for v in record["metrics"].values())
    stats = {}
    for key in METRICS:
        early = [r["metrics"][key] for r in records
                 if r["iteration"] < 500 and key in r["metrics"]]
        late = [r["metrics"][key] for r in records
                if r["iteration"] >= 4500 and key in r["metrics"]]
        stats[key] = {"early": statistics(early), "late": statistics(late)}
    elapsed = records[-1]["time_elapsed"]
    elapsed_seconds = sum(int(v) * k for v, k in zip(elapsed.split(":"), [3600, 60, 1], strict=True))
    requirements = requirements_path.read_text()
    versions = sorted(set(re.findall(r"^torch==(.+)$", requirements, re.M)))
    source = json.loads(summary_path.read_text())
    seeds = ["42", "1337", "2026"]
    raw_runs, raw_sources = {}, {}
    for side, folder in (("M890", m890_runs), ("baseline", baseline_runs)):
        raw_runs[side], raw_sources[side] = extract_runs(folder, side, seeds)
    reference, = (v for k, v in source.items() if k.endswith("_reference")
                  and isinstance(v, dict) and "steady" in v)
    cross = {}
    for seed in seeds:
        assert raw_runs["M890"][seed]["runner_config"] == raw_runs["baseline"][seed]["runner_config"]
        local = source["seeds"][seed]
        assert local["completed"] and local["n_rows"] == 30
        assert local["argv_ok"] and local["motion_sha_ok"] and local["dynamo_off"]
        remote = reference["steady"][seed]
        assert all(math.isfinite(row[key]) for row in (local["steady"], remote) for key in CROSS_METRICS)
        cross[seed] = {"M890": {key: local["steady"][key] for key in CROSS_METRICS},
                       "baseline": {key: remote[key] for key in CROSS_METRICS},
                       "M890_wall_seconds": local["wall"],
                       "M890_vram_peak_mib": local["vram_max_gpu7"],
                       "M890_original_result_sha256": local["json_sha256"],
                       "baseline_wall_seconds": raw_runs["baseline"][seed]["wall_seconds"]}
        assert raw_sources["M890"][seed]["sha256"] == local["json_sha256"]
        assert raw_runs["M890"][seed]["wall_seconds"] == local["wall"]
        for side in ("M890", "baseline"):
            assert all(math.isclose(raw_runs[side][seed]["steady"][key], cross[seed][side][key],
                                    rel_tol=1e-12, abs_tol=1e-12) for key in CROSS_METRICS)
    performance = {}
    for key in PERF_METRICS + ["wall_seconds"]:
        values = {side: [raw_runs[side][s]["wall_seconds"] if key == "wall_seconds"
                         else raw_runs[side][s]["performance"][key]["mean"] for s in seeds]
                  for side in ("M890", "baseline")}
        averages = {side: mean(values[side]) for side in values}
        performance[key] = {**averages,
                            "M890_relative_difference_pct": 100 * (averages["M890"] / averages["baseline"] - 1),
                            "baseline_over_M890_ratio": averages["baseline"] / averages["M890"]}
    aggregates = {}
    for key in CROSS_METRICS:
        local = mean(cross[s]["M890"][key] for s in seeds)
        remote = mean(cross[s]["baseline"][key] for s in seeds)
        aggregates[key] = {"M890": local, "baseline": remote,
                           "M890_relative_difference_pct": 100 * (local / remote - 1)}
    return {
        "schema": "supermimic_training_results_v2",
        "sources": {"training_log_sha256": fingerprint(log_path),
                    "training_log_id": "offline-run-20261209_130429-iqt00opp/output.log",
                    "requirements_sha256": fingerprint(requirements_path),
                    "historical_torch_requirement_entries": versions,
                    "cross_summary_sha256": fingerprint(summary_path),
                    "cross_summary_schema": source["schema"], "cross_run_sources": raw_sources},
        "training": {"task": "SuperMimic-GenCoord-G1", "run_name": "g1_4096_baseline",
                     "num_envs": envs, "configured_iterations": iterations,
                     "log_interval": interval, "log_points": len(records),
                     "last_logged_iteration": records[-1]["iteration"],
                     "last_logged_total_steps": int(records[-1]["metrics"]["Total steps"]),
                     "logger_accumulated_time": elapsed,
                     "logger_accumulated_seconds": elapsed_seconds,
                     "window_definitions": {"early": "0 <= iteration < 500", "late": "4500 <= iteration <= 4990"},
                     "statistics": stats, "records": records},
        "cross_card": {"num_envs": 1024, "iterations": 300, "log_interval": 10,
                       "seeds": seeds, "steady_window": "last 50% of 30 log rows per seed",
                       "sampling_mode": "external", "torch_stack": "historical 2.13 PPU / CUDA builds",
                       "seed_results": cross, "three_seed_means": aggregates,
                       "raw_runs": raw_runs, "performance_means": performance,
                       "iteration_definition": "sampling iteration = log_it * log_interval"},
        "limitations": ["The plots use different scales and statistical windows, not one experiment.",
                        "Historical dependencies list two Torch builds; the actual torch.__file__ was not saved.",
                        "Logger time includes collection and learning only, not container end-to-end wall time.",
                        "Cross-card curves use original per-seed captures; missing initial metrics are not interpolated or zero-filled.",
                        "Short-run wall time includes imports and initialization; its ratio is not a steady-state hardware speedup.",
                        "Training-motion metrics do not replace independent policy playback, standing success rates, or generalization tests."],
    }


def draw(data, output):
    records = data["training"]["records"]
    budget = data["training"]["configured_iterations"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), dpi=150)
    panels = [
        [("Mean reward", "Episode reward"), ("Policy/reward", "Policy reward")],
        [("Loss/state", "State loss"), ("Loss/joint_vel", "Joint velocity loss")],
        [("Mean episode length", "Episode length")],
        [("Metrics/motion/error_body_pos", "Body position error"),
         ("Metrics/motion/error_joint_pos", "Joint position error")],
        [("Policy/grad_norm", "Policy gradient norm")],
        [("Steps per second", "Logged environment steps/s")],
    ]
    for i, (ax, panel) in enumerate(zip(axes.flat, panels, strict=True)):
        for key, label in panel:
            pairs = [(r["iteration"], r["metrics"][key]) for r in records if key in r["metrics"]]
            x, y = np.array(pairs).T
            line, = ax.plot(x, y, lw=0.6, alpha=0.25)
            smooth = np.convolve(y, np.ones(20) / 20, mode="valid")
            ax.plot(x[19:], smooth, color=line.get_color(), lw=1.6, label=label)
        if i in (1, 4):
            ax.set_yscale("log")
        ax.axvspan(budget * 0.9, budget, color="gray", alpha=0.12)
        ax.set_xlim(0, budget)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:g}k")
        ax.set_xlabel("Sampling iteration")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Historical M890 | SuperMimic G1 | 4096 envs | baseline iteration budget\n"
                 "Thin lines show raw samples, thick lines show trailing 20-point means and shading marks the final 10%", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output / (NAME + ".training-curves.png"))
    plt.close(fig)
    cross = data["cross_card"]
    seeds = cross["seeds"]
    fig, axes = plt.subplots(4, 3, figsize=(16, 13), dpi=150, sharex=True, sharey="row")
    titles = ["State loss (log scale)", "Mean episode reward",
              "Mean episode length (steps)", "Policy reward"]
    for row, (key, title) in enumerate(zip(CROSS_METRICS, titles, strict=True)):
        for column, seed in enumerate(seeds):
            ax = axes[row, column]
            for side, color in COLORS.items():
                records = cross["raw_runs"][side][seed]["records"]
                pairs = [(r["iteration"], r["metrics"][key]) for r in records if key in r["metrics"]]
                x, y = np.array(pairs).T
                ax.plot(x, y, color=color, lw=1.5, label=side)
            if row == 0:
                ax.set_yscale("log")
            ax.axvspan(150, 300, color="gray", alpha=0.10)
            ax.set_xlim(0, 300)
            ax.set_title(f"{title} | seed {seed}", fontsize=10)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            if row == 3:
                ax.set_xlabel("Sampling iteration")
    fig.suptitle("Historical M890 vs baseline | 1024 envs x 300 iterations\n"
                 "Original per-seed log values; no smoothing; shaded: final 50%", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output / (NAME + ".baseline-comparison.png"))
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    titles = ["Logged environment throughput (steps/s)", "Collection time (s/log interval)",
              "World-model learning time (s/log interval)", "Policy learning time (s/log interval)"]
    for ax, key, title in zip(axes.flat, PERF_METRICS, titles, strict=True):
        for side, color in COLORS.items():
            series = []
            for seed in seeds:
                records = cross["raw_runs"][side][seed]["records"]
                x = [r["iteration"] for r in records]
                y = [r["metrics"][key] for r in records]
                series.append(y)
                ax.plot(x, y, color=color, alpha=0.25, lw=0.8)
            ax.plot(x, np.mean(series, axis=0), color=color, lw=1.8, label=side)
        ax.axvspan(150, 300, color="gray", alpha=0.10)
        ax.set_xlim(0, 300)
        ax.set_xlabel("Sampling iteration")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Historical M890 vs baseline | Logged throughput and timing\n"
                 "Thin: individual seeds; thick: three-seed mean at each iteration; shaded: final 50%", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output / (NAME + ".baseline-performance.png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Redraw plots directly from the bundled results JSON")
    parser.add_argument("--training-log", type=Path)
    parser.add_argument("--requirements", type=Path)
    parser.add_argument("--cross-summary", type=Path)
    parser.add_argument("--m890-runs", type=Path, help="Original M890 capture directory with SHA256SUMS")
    parser.add_argument("--baseline-runs", type=Path, help="Original baseline capture directory with SHA256SUMS")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    raw_inputs = (args.training_log, args.requirements, args.cross_summary, args.m890_runs, args.baseline_runs)
    if args.data:
        if any(raw_inputs):
            parser.error("--data cannot be combined with raw input arguments")
        raw = args.data.read_bytes()
        data = json.loads(gzip.decompress(raw) if args.data.suffix == ".gz" else raw)
        if data.get("schema") != "supermimic_training_results_v2":
            parser.error("Curve plotting requires v2 results containing original cross-card log records")
    else:
        if not all(raw_inputs):
            parser.error("Generating data requires --training-log, --requirements, --cross-summary, --m890-runs, and --baseline-runs")
        data = extract(*raw_inputs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / (NAME + suffix) for suffix in
               (".training-curves.png", ".baseline-comparison.png", ".baseline-performance.png")]
    data_path = args.output_dir / (NAME + ".training-results.json.gz")
    if not args.data:
        outputs.append(data_path)
    if any(p.exists() for p in outputs):
        parser.error("Refusing to overwrite existing plots or results; specify a new --output-dir")
    if not args.data:
        # Compact JSON preserves all finite log values without publishing local paths or other log content.
        data_path.write_bytes(gzip.compress((json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n").encode(), mtime=0))
    draw(data, args.output_dir)
    print(json.dumps({"training": data["training"]["statistics"],
                      "logger_time": data["training"]["logger_accumulated_time"],
                      "torch_requirement_entries": data["sources"]["historical_torch_requirement_entries"],
                      "cross_card": data["cross_card"]["three_seed_means"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
