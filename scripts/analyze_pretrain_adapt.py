"""Independently validate and aggregate the frozen PickCube adaptation grid."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "evals"
MAIN_CONDITIONS = (
    "scratch", "random", "closest_dtw", "coverage", "panda_compute",
    "dtw_shortlist_random", "dtw_shortlist_coverage",
)
RANDOM_SUBSETS = ("random_seed1", "random_seed2")
CONDITIONS = MAIN_CONDITIONS + RANDOM_SUBSETS

TRAIN_SEEDS = (1000, 1001, 1002)
EVAL_SEEDS = tuple(range(10000, 10050))
STEP = 5000
RUN_NAMES = {
    "scratch": "adapt_panda050_scratch_s{seed}",
    "random": "adapt_panda050_from_random050_s{seed}",
    "closest_dtw": "adapt_panda050_from_closest_dtw050_s{seed}",
    "coverage": "adapt_panda050_from_coverage050_s{seed}",
    "panda_compute": "adapt_panda050_from_panda_compute_s{seed}",
    "random_seed1": "adapt_panda050_from_random_seed1050_s{seed}",
    "random_seed2": "adapt_panda050_from_random_seed2050_s{seed}",
    "dtw_shortlist_random": "adapt_panda050_from_dtw_shortlist_random050_s{seed}",
    "dtw_shortlist_coverage": "adapt_panda050_from_dtw_shortlist_coverage050_s{seed}",
}

COMPARISONS = (
    ("random", "scratch"),
    ("closest_dtw", "scratch"),
    ("coverage", "scratch"),
    ("closest_dtw", "random"),
    ("coverage", "random"),
    ("panda_compute", "scratch"),
    ("random", "panda_compute"),
    ("closest_dtw", "panda_compute"),
    ("coverage", "panda_compute"),
)


def require(condition, message):
    """Stop instead of allowing invalid evidence into a paper statistic."""
    if not condition:
        raise ValueError(message)


def result_path(condition, seed):
    """Derive one primary result path from the independent experiment contract."""
    filename = f"pretrain_adapt_{condition}_s{seed}_step{STEP:06d}.json"
    return RESULTS / filename


def validate_result(key, path):
    """Validate one raw result and independently recompute its success rate."""
    condition, train_seed = key
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]

    require(data["robot"] == "panda", f"{key}: wrong robot")
    require(data["episodes"] == len(EVAL_SEEDS), f"{key}: wrong episode count")
    require(data["seed0"] == EVAL_SEEDS[0], f"{key}: wrong seed0")
    require(data["max_steps"] == 100, f"{key}: wrong evaluation horizon")

    checkpoint_parts = Path(data["checkpoint"]).parts
    expected_run = RUN_NAMES[condition].format(seed=train_seed)
    expected_tail = ("lerobot", "checkpoints", f"{STEP:06d}", "pretrained_model")
    require(len(checkpoint_parts) >= 5, f"{key}: malformed checkpoint path")
    require(checkpoint_parts[-5] == expected_run, f"{key}: wrong checkpoint run")
    require(checkpoint_parts[-4:] == expected_tail, f"{key}: wrong checkpoint step")

    seeds = [row["seed"] for row in rows]
    require(all(type(seed) is int for seed in seeds), f"{key}: non-integer seed")
    require(tuple(seeds) == EVAL_SEEDS, f"{key}: wrong evaluation seeds")
    values = [row["success_once"] for row in rows]
    require(all(type(value) is bool for value in values), f"{key}: non-boolean success")
    rate = sum(values) / len(values)
    require(abs(rate - data["success_once"]) < 1e-12, f"{key}: stored rate mismatch")
    return rate


def main():
    """Validate the complete grid before printing method-level summaries."""
    expected = [(condition, seed) for condition in CONDITIONS for seed in TRAIN_SEEDS]
    paths = {key: result_path(*key) for key in expected}

    actual = {
        path
        for condition in CONDITIONS
        for path in RESULTS.glob(f"pretrain_adapt_{condition}_s*_step{STEP:06d}.json")
    }
    extra = sorted(path.name for path in actual - set(paths.values()))
    require(not extra, f"unexpected primary results: {extra}")

    present = [key for key in expected if paths[key].is_file()]
    missing = [key for key in expected if not paths[key].is_file()]
    checked = {}
    for key in present:
        checked[key] = validate_result(key, paths[key])
        print(key, f"{checked[key]:.0%}")

    grouped = {condition: [] for condition in CONDITIONS}
    for (condition, seed), rate in checked.items():
        grouped[condition].append((seed, rate))
    for condition in CONDITIONS:
        print(f"{condition}: {len(grouped[condition])}/{len(TRAIN_SEEDS)} seeds")

    require(not missing, f"missing {len(missing)} primary results: {missing}")
    print(f"READY: all {len(expected)} primary results validated")

    summary = {}
    for condition in CONDITIONS:
        seed_rates = grouped[condition]
        seeds = tuple(seed for seed, _ in seed_rates)
        require(seeds == TRAIN_SEEDS, f"{condition}: incomplete or unordered seeds")
        rates = [rate for _, rate in seed_rates]
        mean = round(sum(rates) / len(rates), 12)
        print(condition, [f"{rate:.0%}" for rate in rates])
        print("mean", f"{mean:.1%}", "range", f"{min(rates):.0%}-{max(rates):.0%}")
        summary[condition] = {
            "rates": rates,
            "mean": mean,
            "min": min(rates),
            "max": max(rates),
        }

    random_conditions = ("random",) + RANDOM_SUBSETS
    random_means = [summary[name]["mean"] for name in random_conditions]
    random_spread_pp = round((max(random_means) - min(random_means)) * 100, 1)
    print("random subset means", [f"{mean:.1%}" for mean in random_means])
    print("random subset spread", f"{random_spread_pp:.1f} pp")
    random_subset_means = {}
    for name in random_conditions:
        random_subset_means[name] = summary[name]["mean"]
    random_subset_robustness = {
        "means": random_subset_means,
        "spread_pp": random_spread_pp,
    }

    paired = {}
    for method, baseline in COMPARISONS:
        differences = [
            round((checked[(method, seed)] - checked[(baseline, seed)]) * 100, 10)
            for seed in TRAIN_SEEDS
        ]
        label = f"{method}_minus_{baseline}"
        mean_difference = round(sum(differences) / len(differences), 10)
        paired[label] = {"values_pp": differences, "mean_pp": mean_difference}
        print(label, [f"{value:+.0f} pp" for value in differences])
        print("mean", f"{mean_difference:+.1f} pp")

    output = {
        "step": STEP,
        "train_seeds": list(TRAIN_SEEDS),
        "eval_seeds": list(EVAL_SEEDS),
        "summary": summary,
        "random_subset_robustness": random_subset_robustness,
        "paired_differences_pp": paired,
    }
    output_path = ROOT / "docs" / "results" / "pretrain_adapt_summary.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("wrote", output_path)


if __name__ == "__main__":
    main()
