"""Regenerate paired performance figures from the adjacent measurements."""
import csv
import io
from pathlib import Path
from statistics import mean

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
    fig = figure(title, note, 4.2)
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


def overview():
    fig = figure("Single-card performance", "Relative speed for each workload   /   baseline = 100%   /   higher is faster", 5.85)
    ax = fig.add_axes([.04, .09, .92, .70])
    ax.set_xlim(0, 1)
    ax.axis("off")
    rows = [
        ("A   G1 • standard", "A", "Standard", False),
        ("A   G1 • three options", "A", "Mesh schedule", False),
        ("B   Humanoid AMP", None, None, False),
        ("C   Splats • RTPT vs refit", "C render", "RTPT vs V1", False),
        ("C   Splats • refit BVH", "C render", "Variant 1", False),
        ("C   Splats • five views", "C quality", None, True),
        ("D   Camera • pose replay", "D sensor", "Direct", True),
        ("E   WBC • continuation", "E", None, False),
        ("F   SuperMimic • late window", "F training", "Throughput", False),
    ]
    ax.set_ylim(len(rows)-.5, -.5)
    for i, (name, scope, case, latency) in enumerate(rows):
        ax.text(0, i, name, va="center", fontsize=10.5, color=INK)
        if not scope:
            ax.text(.32, i, "Matched baseline timing pending", va="center", color=MUTED, style="italic")
            continue
        b, m = pair(scope, case)
        ratio = b/m if latency else m/b
        ax.barh(i-.155, .57, left=.32, height=.25, color=GOLD)
        ax.barh(i+.155, ratio*.57, left=.32, height=.25, color=BLUE)
        ax.text(.99, i, f"{ratio:.1%}", ha="right", va="center", weight="bold", color=BLUE, size=11)
    fig.text(.04, .033, "Separate workloads and timing windows. See the quality checks before adopting any change.", size=10, color=MUTED)
    save(fig, "overview")


if __name__ == "__main__":
    overview()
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
