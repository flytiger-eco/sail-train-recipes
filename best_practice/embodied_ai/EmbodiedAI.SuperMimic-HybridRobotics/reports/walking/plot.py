"""Check the two-seed results and redraw the single-device comparison."""

import argparse
import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
TRANSITIONS = 4096 * 10 * (150 - 1)
SIDES = ("baseline", "M890")
MODES = ("off", "on")
SEEDS = ("46", "47")


def read_rows(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def results():
    rows = [r for r in read_rows("runs.csv") if r["series"] != "repeat"]
    pairs = read_rows("paired.csv")
    runs = {(r["bf16"], r["seed"], r["platform"]): r for r in rows}
    common = {(p["bf16"], p["seed"]): p for p in pairs}
    if len(rows) != 8 or len(runs) != 8 or len(common) != 4 or len(pairs) != 4:
        raise ValueError("Expected four distinct pairs")
    rates = {}
    for mode in MODES:
        for seed in SEEDS:
            p = common[mode, seed]
            if p["baseline_series"] != runs[mode, seed, "baseline"]["series"]:
                raise ValueError("Wrong baseline series")
            if sum(int(p[f]) for f in ("both", "M890_only", "baseline_only", "neither")) != 192:
                raise ValueError("Incomplete panel")
        for side in SIDES:
            group = [runs[mode, seed, side] for seed in SEEDS]
            for run in group:
                p = common[mode, run["seed"]]
                total = int(p["both"]) + int(p[side + "_only"])
                if int(run["attempts"]) != 192 or total != int(run["completed"]):
                    raise ValueError("Paired and individual completion counts disagree")
            rates[mode, side] = len(group) * TRANSITIONS / sum(float(r["steady_s"]) for r in group)
        ratio = rates[mode, "M890"] / rates[mode, "baseline"]
        print(f'BF16 {mode}   baseline {rates[mode, "baseline"]:,.1f}   '
              f'M890 {rates[mode, "M890"]:,.1f}   change {ratio - 1:+.2%}')
    return rates, common


def plot(rates, common, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ("#355B8A", "#008169")
    ink = "#182F45"
    fig, (speed, error) = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.subplots_adjust(left=.105, right=.96, top=.69, bottom=.21, wspace=.39)
    fig.text(.036, .895, "SuperMimic walking", fontsize=19, color=ink, weight="bold")
    fig.text(.036, .826, "One device per run   /   PyTorch 2.13   /   4,096 environments",
             fontsize=11, color="#506479")
    handles = [Patch(facecolor=c, label=s) for c, s in zip(colors, SIDES)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.965, .956),
               ncol=2, frameon=False, fontsize=11)
    for ax, title in ((speed, "Steady steps/s   ↑"), (error, "Mean endpoint error in metres   ↓")):
        ax.set_title(title, loc="left", pad=13, color=ink, fontsize=13, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E7EE")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, pad=7)
    speed.set(yticks=[1, 0], yticklabels=["BF16 off", "BF16 on*"],
              xticks=[0, 2000, 4000, 6000], xlim=(0, 7000), ylim=(-.55, 1.55))
    for y, mode in zip((1, 0), MODES):
        for i, side in enumerate(SIDES):
            height = y + (.155 if i == 0 else -.155)
            rate = rates[mode, side]
            speed.barh(height, rate, height=.25, color=colors[i])
            speed.text(rate + 90, height, f"{rate:,.0f}", color=colors[i], va="center", weight="bold")
    ticks = [3.4, 2.4, 1, 0]
    labels = []
    for y, (mode, seed) in zip(ticks, ((m, s) for m in MODES for s in SEEDS)):
        labels.append(f"{'On*' if mode == 'on' else 'Off'}   /   Seed {seed}")
        values = [float(common[mode, seed][s + "_xy_m"]) for s in SIDES]
        error.plot(values, [y, y], color="#BECBD8", lw=2.5)
        for i, value in enumerate(values):
            dx, ha = (-10, "right") if value == min(values) else (10, "left")
            error.scatter(value, y, s=76, color=colors[i], zorder=3)
            error.annotate(f"{value:.2f}", (value, y), xytext=(dx, 0), textcoords="offset points",
                           color=colors[i], va="center", ha=ha, weight="bold")
    error.set(yticks=ticks, yticklabels=labels, xlim=(0, 2.37), ylim=(-.6, 4.0),
              xticks=[0, .5, 1, 1.5, 2])
    error.axhline(1.7, color="#DEE6ED", lw=1)
    fig.text(.036, .058, "* BF16 on uses archived baseline runs. Each error pair uses only starts both policies finished.",
             fontsize=10.5, color="#476279")
    with path.open("xb") as output:
        fig.savefig(output, format="png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new PNG with Matplotlib")
    args = parser.parse_args()
    rates, paired = results()
    if args.output:
        plot(rates, paired, args.output)
