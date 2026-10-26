"""Aggregate the two reviewer-requested control experiments."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
EVALS = RESULTS / "evals"
SEEDS = (1000, 1001, 1002)
UNINTERRUPTED_STEPS = (5000, 10000, 15000, 20000, 25000)
RESET_STEPS = (1000, 3000, 5000)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_eval(path: Path, task: str, run_name: str, step: int, episodes: int, seed0: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    checkpoint = PurePosixPath(data["checkpoint"])
    require(
        checkpoint.parts[-5:] == (
            run_name,
            "lerobot",
            "checkpoints",
            f"{step:06d}",
            "pretrained_model",
        ),
        f"{path}: checkpoint identity",
    )
    require(data["task"] == task and data["robot"] == "panda", f"{path}: task/robot")
    require(data["episodes"] == episodes and data["seed0"] == seed0, f"{path}: evaluation set")
    rows = data["rows"]
    require(len(rows) == episodes, f"{path}: row count")
    require([row["seed"] for row in rows] == list(range(seed0, seed0 + episodes)), f"{path}: seeds")
    rate = sum(bool(row["success_once"]) for row in rows) / episodes
    require(abs(rate - data["success_once"]) < 1e-12, f"{path}: stored rate")
    return {"rate": rate, "rows": rows}


def pickcube_results() -> dict:
    output = {"original": {}, "confirmation": {}}
    for label, seed0 in (("original", 10000), ("confirmation", 20000)):
        for seed in SEEDS:
            run = f"review_pickcube_adapt_panda050_from_panda_disjoint050_s{seed}"
            path = EVALS / f"review_pickcube_panda_disjoint_s{seed}_{label}_n50.json"
            output[label][str(seed)] = load_eval(path, "pickcube", run, 5000, 50, seed0)["rate"]
    original = json.loads((RESULTS / "pretrain_adapt_summary.json").read_text())
    confirmation = json.loads((RESULTS / "pickcube_confirmation_summary.json").read_text())
    for label, reference in (("original", original), ("confirmation", confirmation)):
        rates = [output[label][str(seed)] for seed in SEEDS]
        output[label]["mean"] = sum(rates) / len(rates)
        output[label]["references"] = {
            condition: reference["summary"][condition]["rates"]
            for condition in ("scratch", "panda_compute", "random")
        }
        output[label]["panda_disjoint_minus_random_pp"] = [
            100.0 * (left - right)
            for left, right in zip(rates, output[label]["references"]["random"])
        ]
    return output


def pushcube_results() -> dict:
    curves = {"uninterrupted": {}, "reset": {}}
    for seed in SEEDS:
        uninterrupted_run = f"review_pushcube_panda050_uninterrupted_s{seed}"
        uninterrupted = {}
        for step in UNINTERRUPTED_STEPS:
            path = EVALS / f"review_pushcube_uninterrupted_s{seed}_step{step:06d}_n20.json"
            uninterrupted[str(step)] = load_eval(
                path, "pushcube", uninterrupted_run, step, 20, 10000
            )["rate"]
        final_path = EVALS / f"review_pushcube_uninterrupted_s{seed}_step025000_n50.json"
        uninterrupted["25000_n50"] = load_eval(
            final_path, "pushcube", uninterrupted_run, 25000, 50, 10000
        )["rate"]
        curves["uninterrupted"][str(seed)] = uninterrupted

        reset_run = f"review_pushcube_panda050_reset_from20k_s{seed}"
        reset = {}
        for step in RESET_STEPS:
            path = EVALS / f"review_pushcube_reset_s{seed}_step{step:06d}_n20.json"
            reset[str(step)] = load_eval(path, "pushcube", reset_run, step, 20, 10000)["rate"]
        final_path = EVALS / f"review_pushcube_reset_s{seed}_step005000_n50.json"
        reset["5000_n50"] = load_eval(
            final_path, "pushcube", reset_run, 5000, 50, 10000
        )["rate"]
        curves["reset"][str(seed)] = reset

    paper = json.loads((RESULTS / "pushcube_pretrain_adapt_summary.json").read_text())
    curves["paper_references_n50"] = {
        condition: paper["summary"][condition]["rates"]
        for condition in ("scratch", "panda_compute", "random")
    }
    curves["final_means_n50"] = {
        "uninterrupted_25000": sum(
            curves["uninterrupted"][str(seed)]["25000_n50"] for seed in SEEDS
        ) / len(SEEDS),
        "reset_20000_plus_5000": sum(
            curves["reset"][str(seed)]["5000_n50"] for seed in SEEDS
        ) / len(SEEDS),
    }
    return curves


def main() -> None:
    pickcube = pickcube_results()
    pushcube = pushcube_results()
    output = {
        "status": "complete",
        "interpretation": (
            "The PickCube control isolates embodiment at matched source scenes. "
            "The PushCube curves separate uninterrupted optimization from a fresh optimizer/stage reset."
        ),
        "train_seeds": list(SEEDS),
        "pickcube_disjoint_panda_pretraining": pickcube,
        "pushcube_training_schedule": pushcube,
    }
    (RESULTS / "review_controls_summary.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Diagnostic controls",
        "",
        "Generated by `scripts/analyze_review_controls.py`.",
        "",
        "## PickCube: scene-matched disjoint Panda pretraining",
        "",
        "| Evaluation scenes | Seed 1000 | Seed 1001 | Seed 1002 | Mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("original", "confirmation"):
        rates = [100.0 * pickcube[label][str(seed)] for seed in SEEDS]
        lines.append(
            f"| {label} | {rates[0]:.1f} | {rates[1]:.1f} | {rates[2]:.1f} | "
            f"{sum(rates) / len(rates):.1f} |"
        )
    lines += [
        "",
        "## PushCube: training schedule",
        "",
        "Twenty-scene diagnostic curve; the final column is the separate 50-scene endpoint.",
        "",
        "| Schedule | Seed | 5k | 10k | 15k | 20k | 25k | Final n=50 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        row = pushcube["uninterrupted"][str(seed)]
        lines.append(
            f"| uninterrupted | {seed} | {100*row['5000']:.1f} | {100*row['10000']:.1f} | "
            f"{100*row['15000']:.1f} | {100*row['20000']:.1f} | {100*row['25000']:.1f} | "
            f"{100*row['25000_n50']:.1f} |"
        )
    lines += [
        "",
        "For the reset schedule, `+1k/+3k/+5k` start from the uninterrupted 20k checkpoint.",
        "",
        "| Schedule | Seed | At 20k | +1k | +3k | +5k | Final n=50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        base = pushcube["uninterrupted"][str(seed)]["20000"]
        row = pushcube["reset"][str(seed)]
        lines.append(
            f"| reset optimizer | {seed} | {100*base:.1f} | {100*row['1000']:.1f} | "
            f"{100*row['3000']:.1f} | {100*row['5000']:.1f} | {100*row['5000_n50']:.1f} |"
        )
    (RESULTS / "review_controls_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("REVIEW_CONTROLS_SUMMARY_READY")


if __name__ == "__main__":
    main()
