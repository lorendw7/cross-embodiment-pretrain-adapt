"""Rank eligible XArm6 demonstrations by TCP-position DTW to Panda targets."""

import json
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

DATASETS = Path("/workspace/datasets")
panda = LeRobotDataset(
    "local/pickcube_panda_ee_300", root=DATASETS / "pickcube_panda_ee_300"
)
xarm6 = LeRobotDataset(
    "local/pickcube_xarm6_ee_300", root=DATASETS / "pickcube_xarm6_ee_300"
)
ROOT = Path(__file__).resolve().parents[1]
E1_LISTS = ROOT / "docs/results/e1_episode_lists.json"

with open(E1_LISTS) as f:
    lists = json.load(f)
target_indices = lists["panda_base_50"]["episode_indices"]
target_seeds = set(lists["panda_base_50"]["episode_seeds"])
print(len(target_indices), len(target_seeds))
print(target_indices[:5])


def tcp_path(dataset, episode_index):
    """Return frames 1..T of one episode's TCP xyz positions."""
    episode = dataset.meta.episodes[episode_index]
    start = episode["dataset_from_index"]
    end = episode["dataset_to_index"]
    points = [
        dataset[k]["observation.state"][:3].numpy()
        for k in range(start + 1, end)
    ]
    return np.stack(points)


def pairwise_costs(a, b):
    """Return every Euclidean position cost between two TCP paths."""
    differences = a[:, None, :] - b[None, :, :]
    return np.linalg.norm(differences, axis=2)


def dtw_distance(a, b):
    """Return cumulative DTW cost normalized by the longer path length."""
    costs = pairwise_costs(a, b)
    rows, cols = costs.shape
    total = np.full((rows + 1, cols + 1), np.inf)
    total[0, 0] = 0.0
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            previous = min(total[i - 1, j], total[i, j - 1], total[i - 1, j - 1])
            total[i, j] = costs[i - 1, j - 1] + previous
    return total[-1, -1] / max(rows, cols)

PANDA_META = Path(
    "/workspace/demos/demos/PickCube-v1/motionplanning_300/"
    "trajectory.state.pd_ee_delta_pose.physx_cpu.json"
)
XARM6_META = Path(
    "/workspace/demos/demos_xarm6/PickCube-v1/motionplanning/"
    "trajectory.state.pd_ee_delta_pose.physx_cpu.json"
)


def episode_seeds(path):
    """Return episode seeds in dataset-index order."""
    with open(path) as f:
        return [episode["episode_seed"] for episode in json.load(f)["episodes"]]


panda_seeds = set(episode_seeds(PANDA_META))
xarm6_seeds = episode_seeds(XARM6_META)
candidate_indices = [
    i
    for i, seed in enumerate(xarm6_seeds)
    if seed in panda_seeds and seed not in target_seeds
]
print(len(candidate_indices), candidate_indices[:5])

target_paths = [tcp_path(panda, i) for i in target_indices]


def score_source(source_index):
    """Score one XArm6 episode by its nearest Panda target DTW distance."""
    source_path = tcp_path(xarm6, source_index)
    distances = [
        dtw_distance(source_path, target_path) for target_path in target_paths
    ]
    nearest_position = int(np.argmin(distances))
    return {
        "source_episode_index": source_index,
        "source_episode_seed": xarm6_seeds[source_index],
        "score": float(distances[nearest_position]),
    }


results = []
for number, source_index in enumerate(candidate_indices, start=1):
    result = score_source(source_index)
    results.append(result)
    print(number, len(candidate_indices), source_index, round(result["score"], 6))

ranked = sorted(results, key=lambda item: item["score"])
top_50 = ranked[:50]
bottom_50 = ranked[-50:]

top_indices = [item["source_episode_index"] for item in top_50]
bottom_indices = [item["source_episode_index"] for item in bottom_50]
random_indices = lists["matched_new_50"]["xarm6_episode_indices"]

output = {
    "target_episode_indices": target_indices,
    "candidate_count": len(candidate_indices),
    "scores_ascending": ranked,
    "top_50_source_indices": top_indices,
    "bottom_50_source_indices": bottom_indices,
    "random_50_source_indices": random_indices,
}
print(output["candidate_count"], len(output["scores_ascending"]))
print(len(output["target_episode_indices"]))

OUTPUT = ROOT / "docs/results/dtw_scores.json"
with open(OUTPUT, "w") as f:
    json.dump(output, f, indent=2)
print(OUTPUT)
