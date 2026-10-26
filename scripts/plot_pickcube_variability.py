"""Plot PickCube main results and Random-subset robustness views."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("scratch", "panda_compute", "random", "closest_dtw", "coverage", "dtw_shortlist_random", "dtw_shortlist_coverage")
METHOD_LABELS = (
    "Target only\n(5k updates)",
    "Same Panda data\n(25k updates)",
    "Random XArm6",
    "Similar XArm6\n(Closest-DTW)",
    "Coverage XArm6",
    "Similar shortlist\n+ Random",
    "Similar shortlist\n+ Coverage",
)
COMPACT_METHOD_LABELS = (
    "Scratch",
    "Panda-only",
    "Random",
    "Closest-DTW",
    "Coverage",
    "Shortlist\nRandom",
    "Shortlist\nCoverage",
)
RANDOMS = ("random", "random_seed1", "random_seed2")
COLORS = ("#4C78A8", "#F58518", "#54A24B")


def seed_panel(axis, summary, names, labels, title):
    rates = np.array([summary[name]["rates"] for name in names]) * 100
    x = np.arange(len(names))
    offsets = (-0.14, 0.0, 0.14)
    for index, (offset, color) in enumerate(zip(offsets, COLORS)):
        axis.scatter(
            x + offset,
            rates[:, index],
            color=color,
            label=f"training run {1000 + index}",
            s=24,
            zorder=3,
        )
    means = rates.mean(axis=1)
    low, high = rates.min(axis=1), rates.max(axis=1)
    axis.errorbar(
        x,
        means,
        yerr=[means - low, high - means],
        fmt="_",
        color="black",
        capsize=3,
        capthick=1.0,
        elinewidth=1.0,
        markersize=8,
        label="mean and run range",
        zorder=2,
    )
    rotation = 20 if len(names) > 3 else 0
    axis.set_xticks(x, labels, rotation=rotation, ha="right" if rotation else "center")
    axis.set_ylim(0, 100)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.2)


def horizontal_seed_panel(axis, summary, names, labels, title, x_label):
    rates = np.array([summary[name]["rates"] for name in names]) * 100
    y = np.arange(len(names))
    offsets = (-0.18, 0.0, 0.18)
    for index, (offset, color) in enumerate(zip(offsets, COLORS)):
        axis.scatter(
            rates[:, index],
            y + offset,
            color=color,
            label=f"training run {1000 + index}",
            s=24,
            zorder=3,
        )
    means = rates.mean(axis=1)
    low, high = rates.min(axis=1), rates.max(axis=1)
    axis.errorbar(
        means,
        y,
        xerr=[means - low, high - means],
        fmt="|",
        color="black",
        capsize=3,
        capthick=1.0,
        elinewidth=1.0,
        markersize=8,
        label="mean and run range",
        zorder=2,
    )
    axis.set_yticks(y, labels)
    axis.set_xlim(0, 100)
    axis.set_xlabel(x_label)
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.2)


def save_figure(figure, name):
    output = ROOT / "docs/figures" / name
    figure.savefig(output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print("wrote", output.with_suffix(".png"))
    print("wrote", output.with_suffix(".pdf"))


def main():
    original = json.loads((ROOT / "docs/results/pretrain_adapt_summary.json").read_text())["summary"]
    confirmation = json.loads((ROOT / "docs/results/pickcube_confirmation_summary.json").read_text())["summary"]
    pushcube = json.loads(
        (ROOT / "docs/results/pushcube_pretrain_adapt_summary.json").read_text()
    )["summary"]

    plt.rcParams.update(
        {
            "font.size": 8.2,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
        }
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), sharey=True)
    horizontal_seed_panel(
        axes[0],
        original,
        METHODS,
        METHOD_LABELS,
        "A  Original test scenes",
        "PickCube success rate (%)",
    )
    horizontal_seed_panel(
        axes[1],
        confirmation,
        METHODS,
        METHOD_LABELS,
        "B  New test scenes",
        "PickCube success rate (%)",
    )
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        ncol=4,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(figure, "pickcube_main_results")

    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    horizontal_seed_panel(
        axes[0],
        original,
        METHODS,
        METHOD_LABELS,
        "A  PickCube: original scenes",
        "Success rate (%)",
    )
    horizontal_seed_panel(
        axes[1],
        confirmation,
        METHODS,
        METHOD_LABELS,
        "B  PickCube: new scenes",
        "Success rate (%)",
    )
    horizontal_seed_panel(
        axes[2],
        pushcube,
        METHODS,
        METHOD_LABELS,
        "C  PushCube",
        "Success rate (%)",
    )
    axes[0].invert_yaxis()
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        ncol=4,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(figure, "main_task_results")

    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    seed_panel(
        axis,
        original,
        RANDOMS,
        ("Random-0", "Random-1", "Random-2"),
        "Random-50 source subsets",
    )
    axis.set_ylabel("PickCube success rate (%)")
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    save_figure(figure, "pickcube_random_subset_variability")

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(7.1, 2.75),
        sharey=True,
        gridspec_kw={"width_ratios": (1.0, 1.0, 0.72)},
    )
    seed_panel(
        axes[0], original, METHODS, COMPACT_METHOD_LABELS, "Original scenes\n(10000-10049)"
    )
    seed_panel(
        axes[1], confirmation, METHODS, COMPACT_METHOD_LABELS, "New scenes\n(20000-20049)"
    )
    seed_panel(
        axes[2],
        original,
        RANDOMS,
        ("Random-0", "Random-1", "Random-2"),
        "Random-50 subsets",
    )
    axes[0].set_ylabel("PickCube success rate (%)")
    axes[2].legend(frameon=False, loc="lower left", fontsize=6.2)
    figure.tight_layout()
    save_figure(figure, "pickcube_seed_subset_variability")


if __name__ == "__main__":
    main()
