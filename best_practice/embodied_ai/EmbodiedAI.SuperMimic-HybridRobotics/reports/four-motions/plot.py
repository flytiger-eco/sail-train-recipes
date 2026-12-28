"""Rebuild the comparison charts from the adjacent aggregate CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
NAVY = "#162C48"
GREY = "#4E6178"
GRID = "#DAE3EB"
PALETTE = {"baseline": "#4263A6", "M890": "#007D70"}
MOTIONS = ("stand", "walk", "turn", "jump")


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def canvas(title, detail, height):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.04, .93, title, va="center", fontsize=18, color=NAVY, weight="bold")
    fig.text(.04, .86, detail, va="center", color=GREY, fontsize=11)
    keys = [Line2D([], [], color=c, lw=5, label=k) for k, c in PALETTE.items()]
    fig.legend(handles=keys, frameon=False, loc="center right", ncol=2,
               bbox_to_anchor=(.975, .93), handlelength=1.2, fontsize=11)
    return fig


def style(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=8, colors=GREY)
    ax.set_axisbelow(True)


def comparison():
    timing = {(r["platform"], r["motion"]): float(r["steps_per_s"])
              for r in records("training.csv") if r["compilation"] == "off"}
    scores = {r["motion"]: r for r in records("accuracy.csv")
              if r["trial"] == "direct" and (r["split"] == "held" or r["motion"] == "stand")}
    fig = canvas("SuperMimic   /   Four motions", "One device per training run   ·   4,096 environments   ·   Training seed 42", 5.8)
    for i, title in enumerate(["Steady training speed  (steps/s)", "Finished episodes  (out of 192)"]):
        ax = fig.add_axes([.11 + i * .435, .20, .397, .54])
        style(ax)
        ax.set_title(title, loc="left", pad=14, size=12, weight="bold", color=NAVY)
        for j, motion in enumerate(MOTIONS):
            for k, (platform, color) in enumerate(PALETTE.items()):
                x = timing[platform, motion] if i == 0 else int(scores[motion][platform])
                y = 3 - j + (0.16 if k == 0 else -0.16)
                ax.barh(y, x, height=.255, color=color)
                ax.text(x + (95 if i == 0 else 3), y, f"{x:,.0f}", va="center", color=NAVY, size=10)
        ax.set_yticks([3, 2, 1, 0])
        ax.set_yticklabels(["Stand", "Walk", "Turn", "Jump"] if i == 0 else [""] * 4, fontsize=11)
        ax.set_xticks([0, 2000, 4000, 6000] if i == 0 else [0, 48, 96, 144, 192])
        ax.set_xlim(0, 7700 if i == 0 else 219)
        ax.grid(axis="x", color=GRID, linewidth=.75)
    fig.text(.04, .091, "Speed excludes initialization, the first sample and the first learning block. Torch compilation is off.", size=10, color=GREY)
    fig.text(.04, .046, "Both policies run on one M890 evaluator. Stand uses the training clip. The other three clips are held out.", size=10, color=GREY)
    fig.savefig(HERE / "comparison.png", dpi=150)
    plt.close(fig)


def drift():
    data = records("stand.csv")
    fig = canvas("Standing   /   Position drift", "Play resets   ·   192 starts per policy   ·   Mean signed anchor X displacement from reference", 5.6)
    ax = fig.add_axes([.10, .195, .79, .56])
    style(ax)
    ax.grid(color=GRID, linewidth=.75)
    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set(xlim=(0, 10), ylim=(-4.5, 4.8))
    ax.set_ylabel("X displacement (m)", color=GREY)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    for key, color in PALETTE.items():
        rows = [r for r in data if r["policy"] == key]
        t = [float(r["elapsed_s"]) for r in rows]
        x = [float(r["mean_signed_x_m"]) for r in rows]
        ax.plot(t, x, lw=2.8, color=color)
        ax.plot(t[-1], x[-1], "o", color=color, clip_on=False)
        ax.text(10.12, x[-1], f"{x[-1]:+.2f} m", va="center", weight="bold", color=color, size=11)
    fig.text(.10, .047, "Elapsed time (s)   ·   The final sample precedes action 498 at 9.94 s. The reference stays at zero on X.", size=10, color=GREY)
    fig.savefig(HERE / "stand.png", dpi=150)
    plt.close(fig)


def jumps():
    trials = ("original", "retrained_M890", "new_seed")
    rows = {r["trial"]: r for r in records("jump-repeats.csv")}
    fig = canvas(
        "Jump   /   Does the gap repeat?",
        "Held-out clip   ·   Same M890 evaluator within each pair   ·   192 starts per policy",
        5.8,
    )
    for i, title in enumerate(["Episodes finished  /  192", "Mean anchor error  (m)"]):
        ax = fig.add_axes([.165 + i * .406, .245, .35, .47])
        style(ax)
        ax.set_title(title, loc="left", pad=14, size=12, weight="bold", color=NAVY)
        for j, trial in enumerate(trials):
            row = rows[trial]
            for k, (key, color) in enumerate(PALETTE.items()):
                val = float(row[key + "_anchor_m"]) if i else int(row[key])
                y = 2 - j + (.16 if k == 0 else -.16)
                ax.barh(y, val, color=color, height=.255)
                label = f"{val:.3f}" if i else str(val)
                ax.text(val + (.025 if i else 3), y, label, va="center", fontsize=10, color=NAVY)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([] if i else ["Seed 42", "Seed 42, repeat*", "Seed 43"], color=GREY)
        ax.set_xticks([0, .3, .6, .9, 1.2, 1.5] if i else [0, 48, 96, 144, 192])
        ax.set_xlim(0, 1.65 if i else 220)
        ax.grid(axis="x", linewidth=.75, color=GRID)
        ax.tick_params(axis="x", labelcolor=GREY)
    fig.text(.04, .088, "* Only M890 was retrained. The baseline checkpoint was replayed. Lower anchor error is better.", fontsize=10, color=GREY)
    fig.text(.04, .042, "Anchor error is measured over the common tracking interval for each pair of starts.", fontsize=10, color=GREY)
    fig.savefig(HERE / "jump.png", dpi=150)
    plt.close(fig)


def seed_comparison():
    """Use one original training pair per seed. Never count a replay as retraining."""
    data = {}
    for row in records("jump-repeats.csv"):
        if row["trial"] in ("original", "new_seed"):
            for side in PALETTE:
                data[int(row["training_seed"]), side] = int(row[side]), float(row[side + "_anchor_m"])
    for row in records("paired-runs.csv"):
        if row["motion"] == "jump" and row["comparison"] == "platform":
            key = int(row["train_seed"]), row["training_platform"]
            assert key not in data and row["compilation"] == "off" and row["starts"] == "192"
            data[key] = int(row["finished"]), float(row["shared_anchor_m"])
    seeds = sorted({key[0] for key in data})
    assert seeds == [42, 43, 44, 45, 46]
    fig = canvas("G1 jump tracking across training seeds",
                 "Held-out motion   /   192 matched starts per policy   /   direct execution on one M890 evaluator", 6.5)
    for i, title in enumerate(("Completed starts    higher is better", "Mean anchor error (m)    lower is better")):
        ax = fig.add_axes([.095 + i * .487, .165, .391, .57])
        ax.set_title(title, loc="left", fontsize=12, color=NAVY, weight="bold", pad=12)
        ax.set_xlim(0, 222 if not i else 1.93)
        ax.set_xticks([0, 48, 96, 144, 192] if not i else [0, .4, .8, 1.2, 1.6])
        ax.set_yticks(range(len(seeds)), [f"Seed {s}" for s in seeds])
        ax.set_ylim(len(seeds) - .45, -.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.7)
        ax.tick_params(length=0, pad=7, labelcolor=GREY)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for idx, seed in enumerate(seeds):
            for side, offset in zip(PALETTE, (-.16, .16)):
                val = data[seed, side][i]
                ax.barh(idx + offset, val, height=.255, color=PALETTE[side])
                ax.text(val + (.025 if i else 3), idx + offset, f"{val:.3f}" if i else str(val),
                        va="center", fontsize=10, color=PALETTE[side], weight="bold")
    fig.text(.04, .064, "Each row uses one independently trained pair. Repeated evaluations and alternate checkpoints are excluded.",
             color=GREY, fontsize=10)
    fig.text(.04, .026, "Distance is measured from the reference anchor during steps shared by both policies. The completion check ignores horizontal drift.",
             color=GREY, fontsize=10)
    fig.savefig(HERE / "jump-seeds.png", dpi=145)
    plt.close(fig)


def walking_axes(ax, limit):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6, labelsize=9.5, colors=GREY)
    ax.set_ylim(0, limit)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def walking_figure(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), dpi=150)
    fig.subplots_adjust(left=0.075, right=0.982, bottom=0.247, top=0.72, wspace=0.225)
    fig.text(0.06, 0.915, title, fontsize=15, weight="bold", color=NAVY)
    fig.text(0.06, 0.848, subtitle, fontsize=10.3, color=GREY)
    return fig, axes


def save_walking(fig, name):
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=10)
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)


def repeatability():
    rows = records("direct-repeats.csv")
    fig, axes = walking_figure(
        "How often did the same policy change outcome?",
        "192 matched starts per checkpoint and device. Labels count changes between two direct replays.",
    )
    for ax, device in zip(axes, ("6", "7")):
        for i, seed in enumerate(("43", "44", "45")):
            for j, (mode, color) in enumerate((("direct", "#166680"), ("compiled", "#bd520e"))):
                row, = [r for r in rows if r["training_seed"] == seed and
                        r["evaluator"] == device and r["training_mode"] == mode]
                changed, starts = int(row["changed"]), int(row["starts"])
                x = i + (j - 0.5) * 0.34
                label = f"{mode.capitalize()} training" if i == 0 else None
                ax.bar(x, changed / starts, width=0.31, color=color, label=label if ax is axes[0] else None)
                ax.text(x, changed / starts + 0.009, str(changed), ha="center", va="bottom",
                        fontsize=9, color=color, weight="bold")
        ax.set_xticks([0, 1, 2], ["Seed 43", "Seed 44", "Seed 45"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(f"Replay on device {device}", fontsize=11, color=NAVY, pad=12)
        walking_axes(ax, 0.42)
    save_walking(fig, "walking-repeatability.png")


def ordered_replay():
    rows = records("replay-summary.csv")
    sizes = {int(row["starts"]) for row in rows}
    if len(sizes) != 1:
        raise ValueError("Expected one common start count")
    n = sizes.pop()
    fig, (left, right) = walking_figure(
        "Walking repeatability with fixed weights",
        f"{n} matched starts per checkpoint. Labels show counts. Both replays use direct inference.",
    )
    labels = []
    styles = [("ordinary", "#ad520e", "Ordinary replay"), ("ordered", "#11687b", "Fixed-order diagnostic")]
    for i, mode in enumerate(("direct", "compiled")):
        subset = [r for r in rows if r["policy"] == mode]
        seed, = {r["train_seed"] for r in subset}
        labels.append(f"{mode.capitalize()}, seed {seed}")
        for j, (path, color, label) in enumerate(styles):
            row, = [r for r in subset if r["path"] == path]
            flips, a, b = (int(row[key]) for key in ("flips", "A", "B"))
            x = i + (j - 0.5) * 0.33
            left.bar(x, flips / n, 0.28, color=color, label=label if i == 0 else None)
            if flips == 0:
                left.plot([x - 0.13, x + 0.13], [0, 0], color=color, linewidth=3, clip_on=False)
            left.text(x, flips / n + 0.023, str(flips), ha="center", fontsize=11, weight="bold", color=color)
            x = i + (j - 0.5) * 0.42
            right.plot([x, x], [a / n, b / n], lw=2.2, color=color, marker="o")
            right.text(x, max(a, b) / n + 0.044, f"{a} / {b}", ha="center",
                       fontsize=9.8, weight="bold", color=color)
    for ax, limit, title in [(left, 0.55, "Starts that changed outcome"),
                             (right, 1.01, "Completions on replay A / B")]:
        walking_axes(ax, limit)
        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks([0, 1], labels)
        ax.set_title(title, loc="left", fontsize=11, pad=12, weight="semibold", color=NAVY)
    save_walking(fig, "walking-paired.png")


def walk_horizontal():
    """Plot mean XY distance on the same completed starts at every sample."""
    rows = records("walk-horizontal.csv")
    paired, = {int(row["paired"]) for row in rows}
    times = [float(row["elapsed_s"]) for row in rows]
    if len(times) != 498 or any(t != i / 50 for i, t in enumerate(times)):
        raise ValueError("Expected 498 walking samples at 50 Hz")
    fig, ax = plt.subplots(figsize=(9.3, 4.55))
    fig.subplots_adjust(left=.090, right=.862, bottom=.185, top=.775)
    fig.text(.09, .908, f"Walking drift on the same {paired} completed starts",
             fontsize=16, color="#0f263d", fontweight="bold")
    fig.text(.09, .84, "Mean horizontal distance to the target  ·  Held-out clip  ·  "
             "Training seed 43  ·  Common M890 evaluator", fontsize=9.3, color="#45586a")
    for name, color in (("M890", "#007464"), ("baseline", "#3358b1")):
        errors = [float(row[f"{name.lower()}_error_m"]) for row in rows]
        ax.plot(times, errors, color=color, lw=2.5)
        ax.scatter(times[-1], errors[-1], color=color, s=32, zorder=3)
        ax.text(10.14, errors[-1], f"{name}\n{errors[-1]:.2f} m",
                va="center", fontsize=10, color=color, fontweight="bold")
    ax.set(xlim=(0, 10.05), ylim=(0, 3))
    ax.set_ylabel("Error (m)", fontsize=10, color="#142b45")
    ax.set_xlabel("Time since first recorded state (s)", fontsize=10, labelpad=6, color="#142b45")
    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks([i / 2 for i in range(7)])
    ax.grid(axis="y", color="#dfe6eb", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, pad=6, colors="#425568")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(HERE / "walk-horizontal.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    comparison()
    drift()
    jumps()
    seed_comparison()
    repeatability()
    ordered_replay()
    walk_horizontal()
