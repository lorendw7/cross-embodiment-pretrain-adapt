"""Validate and aggregate the clean PushCube regenerated-pool rerun."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "docs/results/evals"
OUTPUT = ROOT / "docs/results/pushcube_rerun_random_subset_summary.json"
DATA_VERIFICATION = (
    ROOT / "docs/results/pushcube_rerun_random_subsets_verification.json"
)
METHODS = ("random_seed0", "random_seed1", "random_seed2")
SEEDS = (1000, 1001, 1002)
EVAL_SEEDS = list(range(10000, 10050))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(method, seed):
    path = EVALS / f"pushcube_pretrain_adapt_rerun_{method}_s{seed}_step005000.json"
    require(path.exists(), f"missing {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_run = f"pushcube_rerun_adapt_panda050_from_{method}050_s{seed}"
    require(data["task"] == "pushcube", f"{path.name}: wrong task")
    require(data["robot"] == "panda", f"{path.name}: wrong robot")
    require(data["checkpoint"].replace("\\", "/").endswith(
        f"/{expected_run}/lerobot/checkpoints/005000/pretrained_model"
    ), f"{path.name}: wrong checkpoint")
    rows = data["rows"]
    require(len(rows) == 50, f"{path.name}: wrong row count")
    require([row["seed"] for row in rows] == EVAL_SEEDS,
            f"{path.name}: wrong evaluation seeds")
    require(all(isinstance(row["success_once"], bool) for row in rows),
            f"{path.name}: non-boolean success")
    rate = sum(row["success_once"] for row in rows) / 50
    require(abs(rate - data["success_once"]) < 1e-12,
            f"{path.name}: stored rate differs")
    return rate


parser = argparse.ArgumentParser()
parser.add_argument("--allow-incomplete", action="store_true")
args = parser.parse_args()
summary = {}
missing = []
for method in METHODS:
    rates = []
    for seed in SEEDS:
        try:
            rates.append(validate(method, seed))
        except ValueError as error:
            if not args.allow_incomplete:
                raise
            missing.append(str(error))
    if rates:
        summary[method] = {
            "rates": rates,
            "mean": sum(rates) / len(rates),
            "min": min(rates),
            "max": max(rates),
        }

if missing:
    print("PUSHCUBE_RERUN_RANDOM_SUBSETS_INCOMPLETE")
    for item in missing:
        print(item)
    print(json.dumps(summary, indent=2))
else:
    verification = json.loads(DATA_VERIFICATION.read_text(encoding="utf-8"))
    require(verification["status"] == "verified", "data verification failed")
    all_means = {method: values["mean"] for method, values in summary.items()}
    result = {
        "task": "pushcube",
        "protocol": "regenerated_pool_independent_replication",
        "train_seeds": list(SEEDS),
        "eval_seeds": EVAL_SEEDS,
        "subsets": summary,
        "subset_means": all_means,
        "subset_mean_spread_pp": 100 * (max(all_means.values()) - min(all_means.values())),
        "data_verification_status": verification["status"],
        "paper_use": "candidate_after_result_audit",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PUSHCUBE_RERUN_RANDOM_SUBSETS_COMPLETE")
    print(json.dumps(result, indent=2))
