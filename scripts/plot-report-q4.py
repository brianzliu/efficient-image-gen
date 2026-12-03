"""Regenerate the report's Q4 benchmark figure from both measurement sessions."""

import csv
import os
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SESSIONS = (
    ROOT / "reports/klein-ablation-pilot/results.csv",
    ROOT / "results/week-9/results.csv",
)
CONFIGURATIONS = (
    "full-50",
    "full-17",
    "fixed-3",
    "taylor-3",
    "spectrum",
    "sharpeuler-17",
    "vde-4",
    "speca-0.1-0.5",
    "speca-0.3-0.5",
    "speca-0.3-1.0",
    "speca-nocheck",
)
METRICS = ("total_s", "lpips", "image_reward")


def summarize_session(path):
    groups = defaultdict(list)
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            groups[row["config"]].append(row)

    summary = {
        name: {metric: mean(float(row[metric]) for row in rows) for metric in METRICS}
        for name, rows in groups.items()
    }
    reference_time = summary["full-50"]["total_s"]
    for metrics in summary.values():
        metrics["speedup"] = reference_time / metrics["total_s"]
    return summary


def main():
    sessions = [summarize_session(path) for path in SESSIONS]
    figure, axes = plt.subplots(1, 3, figsize=(6.5, 3.05), sharey=True)
    figure.subplots_adjust(left=0.24, right=0.985, bottom=0.17, top=0.89, wspace=0.24)

    for row, name in enumerate(CONFIGURATIONS):
        observations = [session[name] for session in sessions if name in session]
        first = observations[0]
        for metric in ("lpips", "image_reward"):
            if not all(isclose(first[metric], item[metric], abs_tol=1e-6) for item in observations):
                raise ValueError(f"The sessions disagree on {metric} for {name}")

        color = "#9b461b" if name == "taylor-3" else "#315671"
        marker = "D" if name == "taylor-3" else "o"
        speedups = sorted({item["speedup"] for item in observations})
        axes[0].plot(speedups, [row] * len(speedups), marker=marker, markersize=4, color=color, linewidth=0.9)
        axes[1].plot(first["lpips"], row, marker=marker, markersize=4, color=color)
        axes[2].plot(first["image_reward"], row, marker=marker, markersize=4, color=color)

    axes[0].set_yticks(range(len(CONFIGURATIONS)), CONFIGURATIONS, size=8, family="monospace")
    axes[0].get_yticklabels()[CONFIGURATIONS.index("taylor-3")].set_weight("bold")
    axes[0].set_ylim(len(CONFIGURATIONS) - 0.5, -0.5)

    axes[0].set(xlim=(0.8, 5.7), xticks=[1, 2, 3, 4, 5], xticklabels=["1×", "2×", "3×", "4×", "5×"])
    axes[1].set(xlim=(-0.012, 0.29), xticks=[0.0, 0.1, 0.2], xticklabels=["0.0", "0.1", "0.2"])
    axes[2].set(xlim=(1.12, 1.49), xticks=[1.2, 1.3, 1.4], xticklabels=["1.2", "1.3", "1.4"])

    panels = (("Speedup", "Higher is faster"), ("LPIPS", "Lower is closer"), ("ImageReward", "Higher is preferred"))
    for axis, (title, label) in zip(axes, panels):
        axis.set_title(title, fontsize=10, weight="bold", loc="left", pad=8)
        axis.set_xlabel(label, fontsize=8)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e8ec", linewidth=0.6)
        axis.tick_params(axis="x", labelsize=8, length=3)
        axis.tick_params(axis="y", length=0)
        for side in ("top", "left", "right"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#8796a1")

    figure.savefig(ROOT / "report/q1_report/figure/q4-tradeoffs.pdf", metadata={"CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
