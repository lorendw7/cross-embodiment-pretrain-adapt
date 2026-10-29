"""Independently validate and aggregate the frozen PushCube experiment."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "evals"
CONDITIONS = (
    "scratch",
    "panda_compute",
    "random",
    "closest_dtw",
    "coverage",
    "dtw_shortlist_random",
    "dtw_shortlist_coverage",
)
TRAIN_SEEDS = (1000, 1001, 1002)
EVAL_SEEDS = tuple(range(10000, 10050))
STEP = 5000
RUN_NAMES = {
    "scratch": "pushcube_adapt_scratch_s{seed}",
    "panda_compute": "pushcube_adapt_panda050_from_panda_compute_s{seed}",
    "random": "pushcube_adapt_panda050_from_random050_s{seed}",
    "closest_dtw": "pushcube_adapt_panda050_from_closest_dtw050_s{seed}",
    "coverage": "pushcube_adapt_panda050_from_coverage050_s{seed}",
    "dtw_shortlist_random": (
        "pushcube_adapt_panda050_from_dtw_shortlist_random050_s{seed}"
    ),
    "dtw_shortlist_coverage": (
        "pushcube_adapt_panda050_from_dtw_shortlist_coverage050_s{seed}"
    ),
}
COMPARISONS = (
    ("random", "scratch"),
    ("random", "panda_compute"),
    ("closest_dtw", "random"),
    ("coverage", "random"),
    ("dtw_shortlist_random", "random"),
    ("dtw_shortlist_coverage", "random"),
    ("dtw_shortlist_coverage", "dtw_shortlist_random"),
)


def require(condition, message):
    """Reject invalid evidence before it can enter a paper statistic."""
    if not condition:
        raise ValueError(message)


def result_path(condition, seed):
    """Derive the expected result filename from the frozen protocol."""
    name = f"pushcube_pretrain_adapt_{condition}_s{seed}_step{STEP:06d}.json"
    return RESULTS / name


def validate_result(condition, train_seed, path):
    """Recompute one success rate from episode rows and verify provenance."""
    key = (condition, train_seed)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]

    require(data["task"] == "pushcube", f"{key}: wrong task")
    require(data["robot"] == "panda", f"{key}: wrong robot")
    require(data["episodes"] == len(EVAL_SEEDS), f"{key}: wrong episode count")
    require(data["seed0"] == EVAL_SEEDS[0], f"{key}: wrong seed0")
    require(data["max_steps"] == 200, f"{key}: wrong evaluation horizon")

    checkpoint_parts = Path(data["checkpoint"]).parts
    expected_run = RUN_NAMES[condition].format(seed=train_seed)
    expected_tail = ("lerobot", "checkpoints", f"{STEP:06d}", "pretrained_model")
    require(len(checkpoint_parts) >= 5, f"{key}: malformed checkpoint path")
    require(checkpoint_parts[-5] == expected_run, f"{key}: wrong checkpoint run")
    require(checkpoint_parts[-4:] == expected_tail, f"{key}: wrong checkpoint step")

    seeds = [row["seed"] for row in rows]
    require(tuple(seeds) == EVAL_SEEDS, f"{key}: wrong evaluation seeds")
    successes = [row["success_once"] for row in rows]
    require(all(type(value) is bool for value in successes), f"{key}: bad success")
    rate = sum(successes) / len(successes)
    require(abs(rate - data["success_once"]) < 1e-12, f"{key}: rate mismatch")
    return rate


def parse_args():
    """Allow progress inspection without weakening the final strict check."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def main():
    """Validate present files; write the paper summary only when all 21 pass."""
    args = parse_args()
    expected = [(condition, seed) for condition in CONDITIONS for seed in TRAIN_SEEDS]
    paths = {key: result_path(*key) for key in expected}
    actual = set(RESULTS.glob(f"pushcube_pretrain_adapt_*_step{STEP:06d}.json"))
    supplemental = {
        RESULTS / f"pushcube_pretrain_adapt_random_seed{subset}_s{seed}_step{STEP:06d}.json"
        for subset in (1, 2)
        for seed in TRAIN_SEEDS
    }
    supplemental |= {
        RESULTS / f"pushcube_pretrain_adapt_rerun_random_seed{subset}_s{seed}_step{STEP:06d}.json"
        for subset in (0, 1, 2)
        for seed in TRAIN_SEEDS
    }
    extras = sorted(path.name for path in actual - set(paths.values()) - supplemental)
    require(not extras, f"unexpected PushCube results: {extras}")

    checked = {}
    for key in expected:
        if paths[key].is_file():
            checked[key] = validate_result(*key, paths[key])
            print(key, f"{checked[key]:.0%}")

    missing = [key for key in expected if key not in checked]
    print(f"PROGRESS: {len(checked)}/{len(expected)} result files validated")
    if missing:
        print("missing", missing)
        if args.allow_incomplete:
            return
        raise ValueError(f"missing {len(missing)} PushCube results")

    summary = {}
    for condition in CONDITIONS:
        rates = [checked[(condition, seed)] for seed in TRAIN_SEEDS]
        mean = round(sum(rates) / len(rates), 12)
        summary[condition] = {
            "rates": rates,
            "mean": mean,
            "min": min(rates),
            "max": max(rates),
        }
        print(condition, [f"{rate:.0%}" for rate in rates], f"mean={mean:.1%}")

    paired = {}
    for method, baseline in COMPARISONS:
        values = [
            round((checked[(method, seed)] - checked[(baseline, seed)]) * 100, 10)
            for seed in TRAIN_SEEDS
        ]
        paired[f"{method}_minus_{baseline}"] = {
            "values_pp": values,
            "mean_pp": round(sum(values) / len(values), 10),
        }

    output = {
        "task": "pushcube",
        "step": STEP,
        "max_steps": 200,
        "train_seeds": list(TRAIN_SEEDS),
        "eval_seeds": list(EVAL_SEEDS),
        "summary": summary,
        "paired_differences_pp": paired,
    }
    output_path = ROOT / "docs" / "results" / "pushcube_pretrain_adapt_summary.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"READY: all {len(expected)} results validated")
    print("wrote", output_path)


if __name__ == "__main__":
    main()
