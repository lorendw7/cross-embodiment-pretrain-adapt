"""Independently validate and aggregate the frozen PickCube confirmation set."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results/evals"
CONDITIONS = (
    "scratch", "panda_compute", "random", "closest_dtw", "coverage",
    "dtw_shortlist_random", "dtw_shortlist_coverage",
)
TRAIN_SEEDS = (1000, 1001, 1002)
EVAL_SEEDS = tuple(range(20000, 20050))
STEP = 5000
RUN_NAMES = {
    "scratch": "adapt_panda050_scratch_s{seed}",
    "panda_compute": "adapt_panda050_from_panda_compute_s{seed}",
    "random": "adapt_panda050_from_random050_s{seed}",
    "closest_dtw": "adapt_panda050_from_closest_dtw050_s{seed}",
    "coverage": "adapt_panda050_from_coverage050_s{seed}",
    "dtw_shortlist_random": "adapt_panda050_from_dtw_shortlist_random050_s{seed}",
    "dtw_shortlist_coverage": "adapt_panda050_from_dtw_shortlist_coverage050_s{seed}",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(condition, train_seed):
    path = RESULTS / f"pickcube_confirmation_{condition}_s{train_seed}_step{STEP:06d}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    key = (condition, train_seed)
    require(data["task"] == "pickcube", f"{key}: wrong task")
    require(data["robot"] == "panda", f"{key}: wrong robot")
    require(data["episodes"] == 50 and len(rows) == 50, f"{key}: wrong episode count")
    require(data["seed0"] == 20000, f"{key}: wrong seed0")
    require(data["max_steps"] == 100, f"{key}: wrong horizon")
    require(data["torch_seed"] == 0, f"{key}: wrong diffusion seed")
    expected_run = RUN_NAMES[condition].format(seed=train_seed)
    parts = Path(data["checkpoint"]).parts
    require(parts[-5] == expected_run, f"{key}: wrong checkpoint run")
    require(parts[-4:] == ("lerobot", "checkpoints", "005000", "pretrained_model"), f"{key}: wrong checkpoint step")
    require(tuple(row["seed"] for row in rows) == EVAL_SEEDS, f"{key}: wrong evaluation scenes")
    values = [row["success_once"] for row in rows]
    require(all(type(value) is bool for value in values), f"{key}: invalid success value")
    rate = sum(values) / len(values)
    require(abs(rate - data["success_once"]) < 1e-12, f"{key}: stored rate mismatch")
    return rate


def main():
    checked = {
        (condition, seed): validate(condition, seed)
        for condition in CONDITIONS
        for seed in TRAIN_SEEDS
    }
    original = json.loads((ROOT / "docs/results/pretrain_adapt_summary.json").read_text(encoding="utf-8"))
    summary = {}
    for condition in CONDITIONS:
        rates = [checked[(condition, seed)] for seed in TRAIN_SEEDS]
        original_rates = original["summary"][condition]["rates"]
        differences = [round((new - old) * 100, 10) for new, old in zip(rates, original_rates)]
        summary[condition] = {
            "rates": rates,
            "mean": round(sum(rates) / len(rates), 12),
            "min": min(rates),
            "max": max(rates),
            "confirmation_minus_original_pp": differences,
            "mean_confirmation_minus_original_pp": round(sum(differences) / len(differences), 10),
        }
        print(condition, [f"{rate:.0%}" for rate in rates], f"mean={summary[condition]['mean']:.1%}")
    output = {
        "protocol_id": "pickcube_confirmation_v1",
        "step": STEP,
        "train_seeds": list(TRAIN_SEEDS),
        "eval_seeds": list(EVAL_SEEDS),
        "summary": summary,
    }
    path = ROOT / "docs/results/pickcube_confirmation_summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("READY: all 21 confirmation results validated")
    print("wrote", path)


if __name__ == "__main__":
    main()
