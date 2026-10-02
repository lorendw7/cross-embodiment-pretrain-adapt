"""Freeze two additional Random-50 subsets from the E3 candidate pool."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "docs/results/dtw_scores.json"
SELECT_COUNT = 50
NEW_RANDOM_SEEDS = (1, 2)

data = json.loads(SCORES.read_text(encoding="utf-8"))
candidate_indices = sorted(
    row["source_episode_index"] for row in data["scores_ascending"]
)

assert len(candidate_indices) == len(set(candidate_indices)) == 249
print("candidate count", len(candidate_indices))

original_path = ROOT / "docs/results/pretrain_random_selection.json"
original_indices = json.loads(original_path.read_text(encoding="utf-8"))[
    "xarm6_episode_indices"
]
seed0_rng = np.random.default_rng(0)
seed0_indices = sorted(
    seed0_rng.choice(candidate_indices, SELECT_COUNT, replace=False).tolist()
)
assert seed0_indices == original_indices
print("seed 0 reproduces original: passed")

for random_seed in NEW_RANDOM_SEEDS:
    rng = np.random.default_rng(random_seed)
    selected_indices = sorted(
        rng.choice(candidate_indices, SELECT_COUNT, replace=False).tolist()
    )
    assert len(selected_indices) == len(set(selected_indices)) == SELECT_COUNT
    assert set(selected_indices).issubset(candidate_indices)

    result = {
        "version": 1,
        "method": "random",
        "candidate_count": len(candidate_indices),
        "selected_count": SELECT_COUNT,
        "random_seed": random_seed,
        "xarm6_episode_indices": selected_indices,
    }
    output = ROOT / f"docs/results/pretrain_random_seed{random_seed}_selection.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"seed {random_seed} first ten:", selected_indices[:10])
    print("wrote:", output.name)
