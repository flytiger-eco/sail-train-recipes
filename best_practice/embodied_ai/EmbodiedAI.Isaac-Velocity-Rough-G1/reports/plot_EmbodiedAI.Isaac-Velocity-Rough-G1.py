"""Recompute statistics and plot archived G1 results offline; no Docker or training."""
import argparse
from itertools import combinations
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAME = "EmbodiedAI.Isaac-Velocity-Rough-G1"
SIDES = ("M890", "baseline")
COLORS = {"M890": "#1764ab", "baseline": "#e37b20"}
FILENAMES = [f"{NAME}.{suffix}.png" for suffix in
             ("training-curves", "baseline-comparison", "baseline-performance")]


def values(run, key, length):
    array = np.asarray(run["series"][key], dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"Missing or nonfinite records: {key}")
    return array


def summarize(data):
    if data["schema_version"] != 1 or data["recipe"] != NAME:
        raise ValueError("Unexpected plot data schema or recipe")
    training = data["training"]
    if (training["num_envs"], training["updates"], training["seed"]) != (4096, 500, 42):
        raise ValueError("Unexpected maintainer training protocol")
    training_stats = {}
    for key in training["series"]:
        array = values(training, key, 500)
        training_stats[key] = {"early": float(array[:50].mean()),
                               "late": float(array[-50:].mean())}
    cross = data["cross_card"]
    if cross["num_envs"] != 4096 or cross["updates"] != 300:
        raise ValueError("Unexpected bilateral PPO protocol")
    stats, rewards = {}, {}
    for side in SIDES:
        runs = cross["runs"][side]
        if (len(runs) != 4 or [r["seed"] for r in runs] != [42, 1042, 2042, 42]
                or [r["rerun"] for r in runs] != [False, False, False, True]):
            raise ValueError(f"Unexpected main-seed / rerun membership: {side}")
        for run in runs:
            for key in run["series"]:
                values(run, key, 300)
        stats[side] = {key: float(np.mean([values(r, key, 300)[200:].mean()
                       for r in runs if not r["rerun"]])) for key in runs[0]["series"]}
        stats[side]["mean4_wall_s"] = float(np.mean([r["wall_s"] for r in runs]))
        rewards[side] = np.stack([values(r, "Train/mean_reward", 300) for r in runs])
        reference = cross["reference"]
        if not np.isclose(stats[side]["Train/mean_reward"], reference["mean3_reward"][side], atol=1e-8, rtol=0):
            raise ValueError(f"Reward differs from frozen judgment: {side}")
        if not np.isclose(stats[side]["mean4_wall_s"], reference["mean4_wall_s"][side], atol=1e-3, rtol=0):
            raise ValueError(f"Wall time differs from frozen judgment: {side}")
    overlap = (np.maximum(rewards["M890"].min(axis=0), rewards["baseline"].min(axis=0))
               <= np.minimum(rewards["M890"].max(axis=0), rewards["baseline"].max(axis=0)))
    if int(overlap.sum()) != 293 or int(overlap[200:].sum()) != 99:
        raise ValueError("Four-run reward envelopes differ from the archived judgment")
    final_means = np.concatenate([rewards[s][:, 200:].mean(axis=1) for s in SIDES])
    observed = abs(final_means[:4].mean() - final_means[4:].mean())
    permutations = []
    for group in combinations(range(8), 4):
        other = [i for i in range(8) if i not in group]
        permutations.append(abs(final_means[list(group)].mean() - final_means[other].mean()))
    p_value = sum(v >= observed - 1e-12 for v in permutations) / len(permutations)
    if not np.isclose(p_value, 38 / 70, atol=1e-12, rtol=0):
        raise ValueError("Permutation result differs from the frozen judgment")
    precision = data["precision"]
    gate_pass = diagnostic_pass = 0
    for item in precision["items"].values():
        diagnostic_pass += item["cross_card_max"] <= item["union_envelope_max"]
        if "cross_card_mean" in item:
            gate_pass += item["cross_card_mean"] <= precision["gate_multiplier"] * item["same_machine_mean_both_sides"]
        else:
            gate_pass += item["cross_card_max"] <= item["union_envelope_max"]
    if (len(precision["items"]), gate_pass, diagnostic_pass) != (13, 13, 5):
        raise ValueError("V2 precision gate / diagnostic counts differ from the archive")
    sim = data["simulation"]
    medians = {}
    for side in SIDES:
        if [r["seed"] for r in sim["runs"][side]] != [42, 1042, 2042]:
            raise ValueError("Unexpected simulation seed order")
        medians[side] = []
        for run in sim["runs"][side]:
            segments = run["segments"]
            if [s["segment"] for s in segments] != list(range(6)):
                raise ValueError("Missing simulation segments")
            rates = np.array([s["env_steps_per_s"] for s in segments])
            walls = np.array([s["wall_s"] for s in segments])
            if not np.isfinite(rates).all() or not (walls > 0).all():
                raise ValueError("Invalid simulation timing")
            if not np.allclose(64 * 500 / walls, rates, rtol=1e-12, atol=1e-8):
                raise ValueError("Simulation rate does not match measured wall time")
            medians[side].append(float(np.median(rates)))
    ratios = np.array(medians["baseline"]) / medians["M890"]
    if not np.isclose(np.median(ratios), sim["baseline_over_m890_median_ratio"], rtol=0, atol=1e-10):
        raise ValueError("Simulation ratio differs from verified archive")
    return {"training_windows": training_stats, "ppo_final100_mean3": stats,
            "ppo_wall_m890_over_baseline": stats["M890"]["mean4_wall_s"] / stats["baseline"]["mean4_wall_s"],
            "reward_envelope_overlap": [int(overlap.sum()), int(overlap[200:].sum())],
            "permutation_p_value": p_value, "v2_gate_pass": int(gate_pass),
            "v2_diagnostic_pass": int(diagnostic_pass),
            "simulation_medians": medians, "simulation_baseline_over_m890": float(np.median(ratios))}


def style(ax, ylabel, window, xlabel="PPO update"):
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.axvspan(*window, color="#909090", alpha=0.12)
    ax.grid(alpha=0.25)


def trailing(array, window=50):
    return np.array([array[max(0, i - window + 1):i + 1].mean() for i in range(len(array))])


def plot_training(data, output):
    run = data["training"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    panels = [("Train/mean_reward", "Mean episode reward"),
              ("Train/mean_episode_length", "Episode length (env steps)"),
              ("Episode_Reward/track_lin_vel_xy_exp", "Linear tracking reward"),
              ("Episode_Reward/track_ang_vel_z_exp", "Angular tracking reward"),
              ("Curriculum/terrain_levels", "Terrain level"),
              ("Loss/value", "Value-function loss")]
    for ax, (key, label) in zip(axes.flat, panels):
        array = values(run, key, 500)
        ax.plot(range(500), array, color=COLORS["M890"], alpha=0.3, lw=0.8, label="Raw")
        ax.plot(range(500), trailing(array), color=COLORS["M890"], lw=1.8, label="Trailing 50-update mean")
        style(ax, label, (450, 499))
        ax.legend(fontsize=8)
    fig.suptitle("M890: 4096 environments x 500 PPO updates, seed 42\nHistorical maintainer run; training metrics, not held-out evaluation")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_comparison(data, output):
    runs = data["cross_card"]["runs"]
    panels = [("Train/mean_reward", "Mean episode reward"),
              ("Loss/value", "Value-function loss"),
              ("Metrics/base_velocity/error_vel_xy", "XY velocity error (m/s)"),
              ("Metrics/base_velocity/error_vel_yaw", "Yaw velocity error (rad/s)")]
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), layout="constrained", sharex=True)
    for column, title in enumerate(("Seed 42", "Seed 1042", "Seed 2042", "Seed 42 rerun")):
        axes[0, column].set_title(title)
        for row, (key, label) in enumerate(panels):
            ax = axes[row, column]
            for side in SIDES:
                ax.plot(range(300), values(runs[side][column], key, 300),
                        color=COLORS[side], lw=1, label=side)
            style(ax, label, (200, 299))
            if row == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Historical M890 / baseline PPO comparison: 4096 environments x 300 updates\nRaw records; final-100 window shaded; rerun excluded from three-seed means")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_performance(data, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    panels = [("Perf/total_fps", "Logged environment steps/s (thousands)"),
              ("Perf/collection_time", "Collection time (s/update)"),
              ("Perf/learning_time", "Learning time (s/update)")]
    for ax, (key, label) in zip(axes.flat, panels):
        for side in SIDES:
            arrays = [values(r, key, 300) for r in data["cross_card"]["runs"][side] if not r["rerun"]]
            if key == "Perf/total_fps":
                arrays = [array / 1000 for array in arrays]
            for array in arrays:
                ax.plot(range(300), array, color=COLORS[side], alpha=0.3, lw=0.7)
            ax.plot(range(300), np.mean(arrays, axis=0), color=COLORS[side], lw=1.6, label=f"{side} mean3")
        style(ax, label, (200, 299))
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    for side in SIDES:
        for run in data["simulation"]["runs"][side]:
            ax.plot(range(6), [s["env_steps_per_s"] / 1000 for s in run["segments"]],
                    color=COLORS[side], marker="o", lw=1, alpha=0.7, label=f"{side} seed {run['seed']}")
    ax.set_title("Independent V3 simulation protocol: 64 envs")
    ax.set_xlabel("Measured 500-step segment index")
    ax.set_ylabel("Simulation environment steps/s (thousands)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Historical performance: PPO logs (three main seeds) and independent simulation segments\nDifferent timing scopes and software stacks; no temporal smoothing")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name(f"{NAME}.training-results.json.gz"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    read = gzip.open if args.data.suffix == ".gz" else open
    with read(args.data, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    stats = summarize(data)
    paths = [args.output_dir / name for name in FILENAMES]
    if any(path.exists() for path in paths):
        parser.error("Output plots already exist; use a new output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for plot, path in zip((plot_training, plot_comparison, plot_performance), paths):
        plot(data, path)
        print(path)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
