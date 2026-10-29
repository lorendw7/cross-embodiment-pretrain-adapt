"""Plot PushCube performance across three frozen Random-50 subsets."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "docs/results/pushcube_rerun_random_subset_summary.json"
RESULT_VERIFICATION = (
    ROOT / "docs/results/pushcube_rerun_random_subset_results_verification.json"
)
OUTPUT = ROOT / "docs/figures/pushcube_rerun_random_subset_variability"
PAPER = ROOT / "paper/acirs-2027-template/figures/pushcube_rerun_random_subset_variability.pdf"
METHODS = ("random_seed0", "random_seed1", "random_seed2")
LABELS = ("Regenerated pool (seed 0)", "Regenerated pool (seed 1)", "Regenerated pool (seed 2)")
COLORS = ("#4c78a8", "#f58518", "#54a24b")


payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
verification = json.loads(RESULT_VERIFICATION.read_text(encoding="utf-8"))
if verification.get("status") != "verified":
    raise SystemExit("refusing paper figure: result verification is incomplete")
figure, axis = plt.subplots(figsize=(7.2, 3.5))
y_positions = np.arange(len(METHODS))

for y, method in zip(y_positions, METHODS, strict=True):
    values = np.asarray(payload["subsets"][method]["rates"]) * 100
    for color, value in zip(COLORS, values, strict=True):
        axis.scatter(value, y, color=color, s=55, zorder=3)
    mean = values.mean()
    axis.errorbar(
        mean,
        y,
        xerr=[[mean - values.min()], [values.max() - mean]],
        fmt="|",
        color="black",
        markersize=15,
        capsize=5,
        linewidth=1.5,
        zorder=2,
    )

axis.set_yticks(y_positions, LABELS)
axis.invert_yaxis()
axis.set_xlim(0, 100)
axis.set_xlabel("PushCube success rate (%)")
axis.set_title("PushCube: sensitivity to the Random-50 source subset", loc="left")
axis.grid(axis="x", color="#dddddd", linewidth=0.8)
handles = [
    plt.Line2D([], [], marker="o", linestyle="", color=color,
               label=f"training run {seed}")
    for color, seed in zip(COLORS, (1000, 1001, 1002), strict=True)
]
handles.append(
    plt.Line2D([], [], marker="|", linestyle="", color="black",
               markersize=12, label="mean and run range")
)
axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.38),
            ncol=4, frameon=False)
figure.tight_layout()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
figure.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
PAPER.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(OUTPUT.with_suffix(".pdf"), PAPER)
print(OUTPUT.with_suffix(".png"))
print(OUTPUT.with_suffix(".pdf"))
print(PAPER)
