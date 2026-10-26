"""Plot the independently validated PushCube adaptation results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "docs" / "results" / "pushcube_pretrain_adapt_summary.json"
OUTPUT = ROOT / "docs" / "figures" / "pushcube_pretrain_adapt"
CONDITIONS = (
    "scratch",
    "panda_compute",
    "random",
    "closest_dtw",
    "coverage",
    "dtw_shortlist_random",
    "dtw_shortlist_coverage",
)
LABELS = (
    "Target only\n5k updates",
    "Same Panda data\n25k updates",
    "Random\nXArm6",
    "Similar\nXArm6",
    "Coverage\nXArm6",
    "Similar shortlist\n+ Random",
    "Similar shortlist\n+ Coverage",
)
COLORS = ("0.72", "C0", "C1", "C2", "C3", "C4", "C5")


def main():
    """Show method means without hiding any of the three training seeds."""
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rows = data["summary"]
    means = [rows[name]["mean"] for name in CONDITIONS]

    figure, axis = plt.subplots(figsize=(10.5, 4.2))
    positions = list(range(len(CONDITIONS)))
    axis.bar(positions, means, color=COLORS, alpha=0.78, width=0.72)

    offsets = (-0.13, 0.0, 0.13)
    for x, name in zip(positions, CONDITIONS):
        rates = rows[name]["rates"]
        axis.scatter(
            [x + offset for offset in offsets],
            rates,
            color="black",
            s=22,
            zorder=3,
        )

    axis.set_xticks(positions, LABELS)
    axis.set_ylabel("PushCube success rate")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(0.0, 1.0)
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    figure.savefig(OUTPUT.with_suffix(".pdf"))
    print("wrote", OUTPUT.with_suffix(".png"))
    print("wrote", OUTPUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
