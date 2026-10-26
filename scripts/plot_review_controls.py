"""Plot the embodiment and training-schedule controls in plain language."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
SEEDS = (1000, 1001, 1002)
COLORS = {
    "scratch": "#7A7A7A",
    "panda_compute": "#4C78A8",
    "random": "#F58518",
    "panda_disjoint": "#54A24B",
    "uninterrupted": "#4C78A8",
    "reset": "#E45756",
}


def pickcube_panel(axis, summary):
    original = json.loads((RESULTS / "pretrain_adapt_summary.json").read_text())["summary"]
    confirmation = json.loads((RESULTS / "pickcube_confirmation_summary.json").read_text())["summary"]
    review = summary["pickcube_disjoint_panda_pretraining"]
    conditions = ("scratch", "panda_compute", "random", "panda_disjoint")
    labels = ("Target only", "Repeat\nPanda-50", "Random\nXArm6", "New\nPanda-50")
    x = np.arange(len(conditions), dtype=float)
    width = 0.34
    for offset, label, source in (
        (-width / 2, "Original scenes", original),
        (width / 2, "Confirmation scenes", confirmation),
    ):
        rates = []
        for condition in conditions:
            if condition == "panda_disjoint":
                key = "original" if label.startswith("Original") else "confirmation"
                values = [review[key][str(seed)] for seed in SEEDS]
            else:
                values = source[condition]["rates"]
            rates.append(100 * np.mean(values))
        axis.bar(
            x + offset,
            rates,
            width,
            label=label,
            color=[COLORS[condition] for condition in conditions],
            alpha=0.70 if offset < 0 else 1.0,
            edgecolor="black",
            linewidth=0.5,
        )
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Success rate (%)")
    axis.set_title("A  PickCube: where does the gain come from?", loc="left", fontweight="bold")
    axis.legend(frameon=False, fontsize=8, loc="upper left")


def pushcube_panel(axis, summary):
    payload = summary["pushcube_training_schedule"]
    steps = np.array([5000, 10000, 15000, 20000, 25000])
    uninterrupted = np.array(
        [[payload["uninterrupted"][str(seed)][str(step)] for step in steps] for seed in SEEDS]
    )
    reset_steps = np.array([20000, 21000, 23000, 25000])
    reset = []
    for seed in SEEDS:
        base = payload["uninterrupted"][str(seed)]["20000"]
        row = payload["reset"][str(seed)]
        reset.append([base, row["1000"], row["3000"], row["5000"]])
    reset = np.asarray(reset)
    for row in uninterrupted:
        axis.plot(steps / 1000, 100 * row, color=COLORS["uninterrupted"], alpha=0.22)
    for row in reset:
        axis.plot(reset_steps / 1000, 100 * row, color=COLORS["reset"], alpha=0.22)
    axis.plot(
        steps / 1000,
        100 * uninterrupted.mean(axis=0),
        marker="o",
        color=COLORS["uninterrupted"],
        label="Continue optimizer (20 scenes)",
    )
    axis.plot(
        reset_steps / 1000,
        100 * reset.mean(axis=0),
        marker="o",
        color=COLORS["reset"],
        label="Reset optimizer at 20k (20 scenes)",
    )
    final_uninterrupted = 100 * np.mean(
        [payload["uninterrupted"][str(seed)]["25000_n50"] for seed in SEEDS]
    )
    final_reset = 100 * np.mean(
        [payload["reset"][str(seed)]["5000_n50"] for seed in SEEDS]
    )
    axis.scatter(
        [25, 25],
        [final_uninterrupted, final_reset],
        marker="*",
        s=130,
        color=[COLORS["uninterrupted"], COLORS["reset"]],
        edgecolor="black",
        linewidth=0.5,
        zorder=5,
        label="Final check (50 scenes)",
    )
    axis.axvline(20, color="#555555", linestyle="--", linewidth=1)
    axis.text(20.2, 4, "20k checkpoint", rotation=90, va="bottom", fontsize=8)
    axis.set_xlim(4, 26)
    axis.set_ylim(0, 100)
    axis.set_xlabel("Total training updates (thousands)")
    axis.set_ylabel("Success rate (%)")
    axis.set_title("B  PushCube: does an optimizer reset hurt?", loc="left", fontweight="bold")
    axis.legend(frameon=False, fontsize=8, loc="best")


def main() -> None:
    summary = json.loads((RESULTS / "review_controls_summary.json").read_text())
    if summary.get("status") != "complete":
        raise ValueError("review controls are incomplete")
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    pickcube_panel(axes[0], summary)
    pushcube_panel(axes[1], summary)
    output = ROOT / "docs/figures/review_controls"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    paper_output = ROOT / "paper/icras-2027-template/figures/review_controls.pdf"
    print("wrote", output.with_suffix(".png"))
    print("wrote", output.with_suffix(".pdf"))
    if paper_output.parent.exists():
        figure.savefig(paper_output, bbox_inches="tight")
        print("wrote", paper_output)


if __name__ == "__main__":
    main()
