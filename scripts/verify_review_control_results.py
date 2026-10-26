"""Independently verify every reviewer-control evaluation before cleanup."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
EVALS = RESULTS / "evals"
SEEDS = (1000, 1001, 1002)


def check(path: Path, task: str, run: str, step: int, episodes: int, seed0: int) -> tuple[float, dict]:
    raw = path.read_bytes()
    data = json.loads(raw)
    parts = PurePosixPath(data["checkpoint"]).parts
    if parts[-5:] != (run, "lerobot", "checkpoints", f"{step:06d}", "pretrained_model"):
        raise ValueError(f"{path}: checkpoint provenance")
    if data["task"] != task or data["robot"] != "panda":
        raise ValueError(f"{path}: task/robot")
    rows = data["rows"]
    if len(rows) != episodes or data["episodes"] != episodes or data["seed0"] != seed0:
        raise ValueError(f"{path}: evaluation size")
    if [row["seed"] for row in rows] != list(range(seed0, seed0 + episodes)):
        raise ValueError(f"{path}: evaluation seeds")
    if not all(type(row["success_once"]) is bool for row in rows):
        raise ValueError(f"{path}: outcome type")
    rate = sum(row["success_once"] for row in rows) / episodes
    if abs(rate - data["success_once"]) > 1e-12:
        raise ValueError(f"{path}: success rate")
    return rate, {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}


def main() -> None:
    summary_path = RESULTS / "review_controls_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        raise ValueError("review control summary is incomplete")
    inputs = []
    rates = {"pickcube": {}, "pushcube_uninterrupted": {}, "pushcube_reset": {}}

    for label, seed0 in (("original", 10000), ("confirmation", 20000)):
        rates["pickcube"][label] = {}
        for seed in SEEDS:
            run = f"review_pickcube_adapt_panda050_from_panda_disjoint050_s{seed}"
            path = EVALS / f"review_pickcube_panda_disjoint_s{seed}_{label}_n50.json"
            rate, provenance = check(path, "pickcube", run, 5000, 50, seed0)
            rates["pickcube"][label][str(seed)] = rate
            inputs.append(provenance)

    for seed in SEEDS:
        run = f"review_pushcube_panda050_uninterrupted_s{seed}"
        rates["pushcube_uninterrupted"][str(seed)] = {}
        for step in (5000, 10000, 15000, 20000, 25000):
            path = EVALS / f"review_pushcube_uninterrupted_s{seed}_step{step:06d}_n20.json"
            rate, provenance = check(path, "pushcube", run, step, 20, 10000)
            rates["pushcube_uninterrupted"][str(seed)][str(step)] = rate
            inputs.append(provenance)
        path = EVALS / f"review_pushcube_uninterrupted_s{seed}_step025000_n50.json"
        rate, provenance = check(path, "pushcube", run, 25000, 50, 10000)
        rates["pushcube_uninterrupted"][str(seed)]["25000_n50"] = rate
        inputs.append(provenance)

        run = f"review_pushcube_panda050_reset_from20k_s{seed}"
        rates["pushcube_reset"][str(seed)] = {}
        for step in (1000, 3000, 5000):
            path = EVALS / f"review_pushcube_reset_s{seed}_step{step:06d}_n20.json"
            rate, provenance = check(path, "pushcube", run, step, 20, 10000)
            rates["pushcube_reset"][str(seed)][str(step)] = rate
            inputs.append(provenance)
        path = EVALS / f"review_pushcube_reset_s{seed}_step005000_n50.json"
        rate, provenance = check(path, "pushcube", run, 5000, 50, 10000)
        rates["pushcube_reset"][str(seed)]["5000_n50"] = rate
        inputs.append(provenance)

    stored_pickcube = summary["pickcube_disjoint_panda_pretraining"]
    for label in ("original", "confirmation"):
        for seed in SEEDS:
            if rates["pickcube"][label][str(seed)] != stored_pickcube[label][str(seed)]:
                raise ValueError("PickCube independent aggregation differs")
    stored_pushcube = summary["pushcube_training_schedule"]
    for seed in SEEDS:
        for key, value in rates["pushcube_uninterrupted"][str(seed)].items():
            if value != stored_pushcube["uninterrupted"][str(seed)][key]:
                raise ValueError("PushCube uninterrupted aggregation differs")
        for key, value in rates["pushcube_reset"][str(seed)].items():
            if value != stored_pushcube["reset"][str(seed)][key]:
                raise ValueError("PushCube reset aggregation differs")
    if len(inputs) != 36 or len({item["path"] for item in inputs}) != 36:
        raise ValueError("expected 36 distinct evaluation files")

    output = {
        "status": "verified",
        "contract": "36 raw evaluation files independently checked before deleting checkpoints",
        "inputs": inputs,
        "rates": rates,
    }
    (RESULTS / "review_controls_verification.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    print("REVIEW_CONTROL_RESULTS_VERIFIED: 36/36 files")


if __name__ == "__main__":
    main()
