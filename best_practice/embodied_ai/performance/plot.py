"""Regenerate paired performance figures from the adjacent measurements."""
import csv
import io
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
INK, MUTED, GOLD, BLUE = "#132F45", "#4B6173", "#BD5B20", "#007674"
with (ROOT / "pairs.csv").open(encoding="utf-8") as src:
    data = list(csv.DictReader(src))


def pair(scope, case=None):
    rows = [r for r in data if r["workload"] == scope and (case is None or r["case"] == case)]
    assert rows and len({r["unit"] for r in rows}) == 1
    return tuple(mean(float(r[key]) for r in rows) for key in ("baseline", "M890"))


def figure(title, subtitle, height):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(.04, 1-.36/height, title, size=18, weight="bold", color=INK)
    fig.text(.04, 1-.63/height, subtitle, size=10.5, color=MUTED)
    for x, name, color in [(.755, "baseline", GOLD), (.884, "M890", BLUE)]:
        fig.text(x, 1-.33/height, "■ " + name, size=11, color=color, weight="bold")
    return fig


def save(fig, name):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).convert("RGB").quantize(192).save(ROOT / (name + ".png"), optimize=True)


def chart(code, title, note, panels):
    fig = figure(title, note, 5.2 if code in ("matrices", "policy") else 4.2)
    for i, (heading, scope, cases, decimals) in enumerate(panels):
        x = .04 + i * .48
        fig.text(x, .733, heading, size=11, weight="bold", color=INK)
        rows = [(label, pair(scope, label)) for label in cases]
        ax = fig.add_axes([x + .102, .045, .345, .625])
        ax.axis("off")
        ax.set_xlim(0, max(max(values) for _, values in rows) * 1.32)
        ax.set_ylim(len(rows)-.48, -.52)
        ax.axvline(0, color="#BBCBD3", lw=1)
        gap = min(.17, .045 * len(rows))
        for j, (label, values) in enumerate(rows):
            ax.text(-.025, j, label, ha="right", va="center", color=INK,
                    transform=ax.get_yaxis_transform(), fontsize=10)
            for offset, value, color in zip((-gap, gap), values, (GOLD, BLUE)):
                ax.barh(j+offset, value, height=1.66*gap, color=color)
                ax.annotate(f"{value:,.{decimals}f}", (value, j+offset), xytext=(5, 0),
                            textcoords="offset points", va="center", color=color, weight="bold")
    save(fig, code)


def amp_rates():
    path = ROOT.parent / "EmbodiedAI.Humanoid-AMP-isaac-sim" / "reports" / "walk" / "timing.csv"
    with path.open(encoding="utf-8") as src:
        runs = list(csv.DictReader(src))
    return tuple(median(float(r["after_16"]) for r in runs if r["device"] == d)
                 for d in ("baseline", "M890"))


def walk_rates():
    path = ROOT.parent / "EmbodiedAI.SuperMimic-HybridRobotics" / "reports" / "walking" / "runs.csv"
    with path.open(encoding="utf-8") as src:
        rows = [r for r in csv.DictReader(src) if r["series"] == "main" and r["bf16"] == "off"]
    rates, times = [], []
    for platform in ("baseline", "M890"):
        group = [r for r in rows if r["platform"] == platform]
        if sorted(r["seed"] for r in group) != ["46", "47"]:
            raise ValueError("Expected one walking run per training seed")
        rates.append(6103040 / mean(float(r["steady_s"]) for r in group))
        times.append(mean(sum(float(r[k]) for k in ("steady_s", "startup_sample_s", "startup_learning_s"))
                          for r in group))
    return rates, times


def overview():
    fig = figure("Single-card performance", "Relative speed for each workload   /   baseline = 100%   /   higher is faster", 6.4)
    ax = fig.add_axes([.04, .09, .92, .70])
    ax.set_xlim(0, 1)
    ax.axis("off")
    rows = [
        ("A   G1 • standard", "A", "Standard", False),
        ("A   G1 • three options", "A", "Mesh schedule", False),
        ("B   AMP • updates 17–1,024", "B training", None, False),
        ("C   Splats • RTPT vs refit", "C render", "RTPT vs V1", False),
        ("C   Splats • refit BVH", "C render", "Variant 1", False),
        ("C   Splats • five views", "C quality", None, True),
        ("D   Camera • pose replay", "D sensor", "Direct", True),
        ("E   WBC • continuation", "E continuation", None, False),
        ("F   Walk • steady training", "F steady", None, False),
        ("F   Walk • including startup", "F elapsed", None, True),
    ]
    walk, elapsed = walk_rates()
    measured = {"B training": amp_rates(), "F steady": walk, "F elapsed": elapsed}
    ax.set_ylim(len(rows)-.5, -.5)
    for i, (name, scope, case, latency) in enumerate(rows):
        ax.text(0, i, name, va="center", fontsize=10.5, color=INK)
        b, m = measured[scope] if scope in measured else pair(scope, case)
        ratio = b/m if latency else m/b
        ax.barh(i-.155, .46, left=.32, height=.25, color=GOLD)
        ax.barh(i+.155, ratio*.46, left=.32, height=.25, color=BLUE)
        ax.text(.99, i, f"{ratio:.1%}", ha="right", va="center", weight="bold", color=BLUE, size=11)
    fig.text(.04, .033, "Separate workloads and timing windows. See the quality checks before adopting any change.", size=10, color=MUTED)
    save(fig, "overview")


def wbc_cache():
    with (ROOT / "wbc-cache.csv").open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    updates = [int(r["update"]) - 41550 for r in rows]
    fig = plt.figure(figsize=(11, 4.1), facecolor="white")
    fig.text(.04, .89, "E   M890 continuation", size=18, weight="bold", color=INK)
    fig.text(.04, .816, "Logged seconds per update   /   logarithmic scale   /   lower is faster", color=MUTED, size=10.5)
    ax = fig.add_axes([.078, .17, .875, .565])
    ax.set_yscale("log", base=2)
    ax.set_ylim(3.25, 270)
    ticks = [4, 8, 16, 32, 64, 128, 256]
    ax.set_yticks(ticks, labels=ticks)
    ax.set_xticks(updates)
    ax.set_xlim(.65, 20.35)
    ax.set_xlabel("Update after resuming from step 41,550", color=MUTED, labelpad=7)
    ax.grid(axis="y", color="#DFE7EB")
    ax.tick_params(colors=MUTED, length=0, pad=7)
    for side in ax.spines.values():
        side.set_visible(False)
    for key, label, color, marker, size in [
            ("first", "Initial SDK cache", INK, "o", 7), ("reuse", "Reused SDK cache", BLUE, "D", 4)]:
        values = [float(r[key + "_seconds"]) for r in rows]
        ax.plot(updates, values, color=color, label=label, marker=marker, markersize=size, lw=1.8)
        for i in (0, 4):
            ax.annotate(f"{values[i]:.2f} s", (updates[i], values[i]), xytext=(7, 3),
                        textcoords="offset points", color=color, weight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.37), frameon=False, labelcolor=INK)
    save(fig, "wbc-cache")


def paired_policy():
    with (ROOT / "policy-paired.csv").open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    seeds = ["42", "1337", "2026"]
    fig = plt.figure(figsize=(11, 4.55), facecolor="white")
    fig.text(.04, .905, "F   Paired training repeats on M890", size=18, weight="bold", color=INK)
    fig.text(.04, .835, "1,024 environments   /   300 iterations   /   two independent trainings per setting and seed",
             size=10.5, color=MUTED)
    fig.text(.72, .9, "● Original", size=11, weight="bold", color=INK)
    fig.text(.85, .9, "● Cached", size=11, weight="bold", color=BLUE)
    for x, key, title, digits in [
        (.12, "mean_eval_reward", "Closed-loop reward per step", 5),
        (.61, "logged_steps_per_s", "Training steps per second", 0),
    ]:
        ax = fig.add_axes([x, .205, .337, .46])
        ax.set_title(title, loc="left", color=INK, weight="bold", size=11, pad=16)
        values = [float(r[key]) for r in rows]
        lo, hi = min(values), max(values)
        span = hi - lo
        ax.set_xlim(lo - .09 * span, hi + .36 * span)
        ax.set_ylim(2.48, -.52)
        ax.set_yticks(range(len(seeds)), ["Seed " + s for s in seeds], color=INK)
        ax.set_xticks([lo + f * span for f in (0, .5, 1)])
        ax.set_xticklabels([f"{lo + f * span:,.{min(digits, 4)}f}" for f in (0, .5, 1)])
        ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color="#E1E9ED", linewidth=.9)
        for i, seed in enumerate(seeds):
            for mode, off, color in [("direct", -.185, INK), ("cache", .185, BLUE)]:
                v = sorted(float(r[key]) for r in rows if r["training_seed"] == seed and r["loader"] == mode)
                assert len(v) == 2
                ax.plot(v, [i + off] * 2, color=color, marker="o", lw=1.6, ms=5)
                ax.annotate(f"{mean(v):,.{digits}f}", (v[-1], i + off), xytext=(7, 0), textcoords="offset points",
                            color=color, va="center", fontsize=9, weight="bold")
    fig.text(.04, .048, "Dots show individual runs and labels show means. Each checkpoint used the original loader for three evaluation seeds.",
             color=MUTED, size=9.5)
    save(fig, "policy-paired")


def motion_comparison():
    with (ROOT / "motion-training.csv").open(encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    with (ROOT / "motion-evaluations.csv").open(encoding="utf-8") as f:
        evaluations = list(csv.DictReader(f))
    motions = ("walk", "turn", "jump")
    variants = (("baseline", "direct", GOLD), ("M890", "direct", INK), ("M890", "cache", BLUE))
    fig = plt.figure(figsize=(12, 5.9), facecolor="white")
    fig.text(.035, .904, "F   SuperMimic on dynamic motions", size=18, color=INK, weight="bold")
    fig.text(.035, .844, "1,024 environments   /   300 iterations   /   two training seeds per motion and configuration",
             color=MUTED, size=10.5)
    for x, label, (_, _, color) in zip((.035, .157, .312), ("baseline", "M890 original", "M890 cached"), variants):
        fig.text(x, .75, "■ " + label, color=color, weight="bold", size=10)
    fig.text(.035, .687, "Training steps/s   ↑", color=INK, weight="bold", size=11)
    fig.text(.55, .75, "Held-out motion   /   M890 cache vs original", color=INK, weight="bold", size=11)
    ax = fig.add_axes([.10, .155, .377, .49])
    ax.axis("off")
    ax.set_ylim(2.5, -.5)
    ax.set_xlim(0, max(float(r["logged_steps_per_s"]) for r in train) * 1.21)
    ax.axvline(0, color="#BCCBD6")
    metrics = (("Reward ↑", "reward"), ("Body error ↓", "body_m"), ("Joint error ↓", "joint_rad"))
    for j, (name, _) in enumerate(metrics):
        fig.text(.607 + .146 * j, .687, name, color=MUTED, size=10.4, ha="center", weight="bold")
    for i, m in enumerate(motions):
        ax.text(-.03, i, m.capitalize(), transform=ax.get_yaxis_transform(), va="center", ha="right",
                color=INK, weight="bold", size=10.5)
        for dy, (system, mode, color) in zip((-.25, 0, .25), variants):
            runs = [r for r in train if (r["motion"], r["system"], r["loader"]) == (m, system, mode)]
            assert sorted(r["training_seed"] for r in runs) == ["1337", "42"]
            value = mean(float(r["logged_steps_per_s"]) for r in runs)
            ax.barh(i + dy, value, height=.193, color=color)
            ax.annotate(f"{value:,.0f}", (value, i + dy), xytext=(4, 0), textcoords="offset points",
                        va="center", weight="bold", color=color, size=9.7)
        for j, (_, key) in enumerate(metrics):
            vals = []
            for mode in ("direct", "cache"):
                cases = [r for r in evaluations if (r["motion"], r["system"], r["loader"], r["clip"])
                         == (m, "M890", mode, "held")]
                assert len(cases) == 6
                vals.append(mean(float(r[key]) for r in cases))
            pct = 100 * (vals[1] / vals[0] - 1)
            x, y = .607 + .146 * j, .645 - (i + .5) * .49 / 3
            fig.text(x, y + .018, f"{pct:+.2f}%", ha="center", va="center", color=INK, size=13.5, weight="bold")
            fig.text(x, y - .03, f"{vals[0]:.5f} → {vals[1]:.5f}", ha="center", va="center", color=MUTED, size=9.2)
    if any(int(r["clip_completed"]) for r in evaluations):
        raise ValueError("Update the completion note for these trials")
    fig.text(.035, .10, "No policy completed a clip from the start after 300 iterations.", color=GOLD, weight="bold", size=10.3)
    fig.text(.035, .061, "Rates average the last 15 logged intervals. Each checkpoint used the original loader for three evaluation seeds.",
             color=MUTED, size=9.8)
    fig.text(.035, .024, "Arrows in headings indicate the preferred direction. Body error is in metres and joint vector error is in radians.",
             color=MUTED, size=9.8)
    save(fig, "motion-comparison")


def ppo_stages():
    with (ROOT / "wbc-ppo.csv").open(encoding="utf-8") as src:
        runs = {r["affinity"]: r for r in csv.DictReader(src)}
    names = [
        ("Backward", "backward_ms"), ("Forward", "forward_ms"),
        ("Gradient checks and clipping", "check_and_clip_ms"),
        ("Optimizer", "optimizer_ms"), ("Minibatch preparation", "minibatch_ms"),
        ("Loss", "loss_ms"), ("Statistics", "stats_ms"),
    ]
    fig = plt.figure(figsize=(11, 4.6), facecolor="white")
    fig.text(.04, .905, "E   M890 PPO update", size=18, weight="bold", color=INK)
    fig.text(.04, .836, "Mean milliseconds per update   /   20 minibatches   /   original gradient checks",
             size=10.5, color=MUTED)
    ax = fig.add_axes([.29, .105, .64, .65])
    ax.axis("off")
    ax.set_ylim(len(names) - .5, -.5)
    ax.set_xlim(0, 1000)
    ax.axvline(0, color="#BBCBD3", lw=1)
    for i, (label, key) in enumerate(names):
        ax.text(-.02, i, label, ha="right", va="center", fontsize=10.5, color=INK,
                transform=ax.get_yaxis_transform())
        for offset, scope, color in [(-.18, "default", INK), (.18, "local", BLUE)]:
            ms = float(runs[scope][key])
            ax.barh(i + offset, ms, height=.29, color=color)
            ax.annotate(f"{ms:.1f}", (ms, i + offset), xytext=(5, 0), textcoords="offset points",
                        color=color, weight="bold", va="center", fontsize=9)
    fig.text(.76, .91, "■ Default placement", color=INK, weight="bold")
    fig.text(.76, .85, "■ Local NUMA node", color=BLUE, weight="bold")
    fig.text(.04, .035, "Stream events over updates 6–20. Gaps between measured stages are excluded.",
             size=10, color=MUTED)
    save(fig, "wbc-ppo")


if __name__ == "__main__":
    overview()
    wbc_cache()
    ppo_stages()
    paired_policy()
    motion_comparison()
    chart("policy", "F   SuperMimic replay", "Mean of updates 5–13   /   64 environments   /   lower is faster   /   separate units", [
        ("Original policy graph   ·   ms per update", "F policy graph",
         ["Backward", "Reward", "Ref + sensor", "Actor", "Critic", "Dynamics", "Other"], 1),
        ("160 steps and one update   ·   seconds", "F replay cycle",
         ["Cycle / direct", "Cycle / cache", "Collect / direct", "Collect / cache",
          "Policy / direct", "Policy / cache"], 3)])
    chart("matrices", "Matrix replay", "Milliseconds per operation   /   lower is faster   /   TF32 labels mean permitted   /   separate scales", [
        ("A and B   ·   matrix product with bias", "GEMM A-B",
         ["A • FP32", "A • TF32", "B • FP32", "B • TF32", "B • BF16"], 4),
        ("E and F   ·   BF16 unless marked", "GEMM E-F",
         ["E • Forward", "E • Input grad", "E • Wt grad", "E • K 1,645",
          "F • World", "F • Policy", "F • TF32"], 3)])
    chart("amp-forward", "B   Humanoid AMP", "Three forward passes   /   ms per batch of 4,096   /   excludes physics and learning", [
        ("Eager   ·   lower is faster", "B eager", ["Trial 1", "Trial 2", "Trial 3"], 3),
        ("Captured   ·   lower is faster", "B graph", ["Trial 1", "Trial 2", "Trial 3"], 3)])
    chart("camera-blocks", "D   Camera kernel block size", "Fixed pose replay   /   ms for two cameras   /   lower is faster", [
        ("Sweep 1   ·   threads per block", "D blocks 1", ["32", "64", "128", "256"], 3),
        ("Sweep 2   ·   threads per block", "D blocks 2", ["64", "256", "384", "512"], 3)])
    chart("splats", "C   Gaussian Splats", "First row pairs native RTPT with software variant 1   /   all other rows use software on both systems", [
        ("Fixed view   ·   FPS, higher is faster", "C render", ["RTPT vs V1", "Variant 0", "Variant 1", "Variant 3", "Variant 5", "Variant 6"], 2),
        ("Quality phases   ·   seconds, lower is faster", "C quality", ["Front", "Left", "Right", "High", "Glass"], 2)])
    chart("camera", "D   Two USD cameras", "Mean latency for both cameras   /   lower is faster   /   different timing scopes", [
        ("Warp replay   ·   ms per sensor update", "D sensor", ["Direct", "Graph"], 3),
        ("Live simulation   ·   ms per step", "D live", ["Full step"], 2)])
    chart("wbc", "E   Whole-body control", "Two continuation runs per system   /   cross-card quality checks failed", [
        ("Logged steps/s   ·   higher is faster", "E", ["Seed 1337", "Seed 2026"], 0),
        ("Seconds per update   ·   lower is faster", "E phases", ["Collection", "Learning"], 3)])
    chart("supermimic", "F   SuperMimic", "Time in seconds   /   lower is faster   /   independent training budgets", [
        ("Historical late window   ·   logged phases", "F training", ["Collection", "World model", "Policy"], 3),
        ("Short run   ·   process duration", "F cache", ["Empty", "Reused"], 1)])
