"""Select paired Random and Coverage subsets from one frozen DTW shortlist."""

import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "docs/results/dtw_scores.json"
SHORTLIST_SIZE = 100
SELECT_COUNT = 50
RANDOM_SEED = 0

XARM6_H5 = Path(
    "/workspace/demos/demos_xarm6/PickCube-v1/motionplanning/trajectory.state.pd_joint_pos.physx_cpu.h5"
)
N_EXTRA = 24


data = json.loads(SCORES.read_text(encoding="utf-8"))
shortlist = data["scores_ascending"][:SHORTLIST_SIZE]
print(len(shortlist), shortlist[0], shortlist[-1])

shortlist_indices = [row["source_episode_index"] for row in shortlist]
shortlist_scores = [row["score"] for row in shortlist]

assert len(shortlist_indices) == SHORTLIST_SIZE
assert len(shortlist_indices) == len(set(shortlist_indices))
assert shortlist_scores == sorted(shortlist_scores)
print("shortlist checks: passed")


rng = np.random.default_rng(RANDOM_SEED)
random_positions = rng.choice(len(shortlist), SELECT_COUNT, replace=False)
random_indices = sorted(shortlist_indices[position] for position in random_positions)
assert len(random_indices) == len(set(random_indices)) == SELECT_COUNT
assert set(random_indices).issubset(shortlist_indices)
print("random first ten:", random_indices[:10])

random_result = {
    "version": 1,
    "method": "dtw_shortlist_random",
    "shortlist_size": SHORTLIST_SIZE,
    "selected_count": SELECT_COUNT,
    "random_seed": RANDOM_SEED,
    "xarm6_episode_indices": random_indices,
}

random_path = ROOT / "docs/results/dtw_shortlist_random_selection.json"
random_path.write_text(json.dumps(random_result, indent=2) + "\n", encoding="utf-8")
print("wrote:", random_path)


def episode_features(file, index):
    """Extract the initial scene and TCP xyz path for one raw episode."""
    obs = file[f"traj_{index}"]["obs"][:]
    n_robot = (obs.shape[1] - N_EXTRA) // 2
    extras = obs[:, 2 * n_robot:]
    return {"cube": extras[0, 11:14], "goal": extras[0, 8:11], "tcp": extras[:, 1:4]}


with h5py.File(XARM6_H5) as file:
    features = [episode_features(file, index) for index in shortlist_indices]
print("feature episodes:", len(features))
print("first cube:", np.round(features[0]["cube"], 4))
print("first goal:", np.round(features[0]["goal"], 4))


def resample_path(path, count=32):
    """Interpolate a variable-length xyz path to fixed normalized time points."""
    old_time = np.linspace(0.0, 1.0, len(path))
    new_time = np.linspace(0.0, 1.0, count)
    columns = [
        np.interp(new_time, old_time, path[:, axis]) for axis in range(3)
    ]
    return np.stack(columns, axis=1)


cube_positions = np.stack([item["cube"] for item in features])
goal_positions = np.stack([item["goal"] for item in features])
scene_features = np.concatenate([cube_positions, goal_positions], axis=1)
scene_mean = scene_features.mean(axis=0)
scene_std = scene_features.std(axis=0)
varying = scene_std > 1e-6
scaled_scenes = (scene_features[:, varying] - scene_mean[varying]) / scene_std[varying]
print("scene features:", scaled_scenes.shape)

tcp_paths = np.stack([resample_path(item["tcp"]) for item in features])
centered_paths = tcp_paths - tcp_paths[:, :1, :]
print("tcp paths:", centered_paths.shape)
print("first centered start:", np.round(centered_paths[0, 0], 4))


scene_diff = scaled_scenes[:, None, :] - scaled_scenes[None, :, :]
scene_distances = np.linalg.norm(scene_diff, axis=2)
path_diff = centered_paths[:, None] - centered_paths[None, :]
path_distances = np.linalg.norm(path_diff, axis=3).mean(axis=2)
upper = np.triu_indices(len(shortlist_indices), k=1)
scene_scale = np.median(scene_distances[upper])
path_scale = np.median(path_distances[upper])
print("distance scales:", round(float(scene_scale), 4), round(float(path_scale), 4))

SCENE_WEIGHT = 0.5
PATH_WEIGHT = 0.5
coverage_distances = SCENE_WEIGHT * scene_distances / scene_scale
coverage_distances += PATH_WEIGHT * path_distances / path_scale
assert np.allclose(coverage_distances, coverage_distances.T)
assert np.allclose(np.diag(coverage_distances), 0.0)
print("coverage matrix:", coverage_distances.shape)

mean_distances = coverage_distances.mean(axis=1)
selected_positions = [int(np.argmin(mean_distances))]
while len(selected_positions) < SELECT_COUNT:
    nearest = coverage_distances[:, selected_positions].min(axis=1)
    nearest[selected_positions] = -np.inf
    selected_positions.append(int(np.argmax(nearest)))


selection_order = [shortlist_indices[position] for position in selected_positions]
coverage_indices = sorted(selection_order)
assert len(coverage_indices) == len(set(coverage_indices)) == SELECT_COUNT
assert set(coverage_indices).issubset(shortlist_indices)
print("coverage first ten:", coverage_indices[:10])

coverage_result = {
    "version": 1,
    "method": "dtw_shortlist_coverage",
    "shortlist_size": SHORTLIST_SIZE,
    "selected_count": SELECT_COUNT,
    "scene_weight": SCENE_WEIGHT,
    "path_weight": PATH_WEIGHT,
    "selection_order": selection_order,
    "xarm6_episode_indices": coverage_indices,
}

coverage_path = ROOT / "docs/results/dtw_shortlist_coverage_selection.json"
coverage_path.write_text(
    json.dumps(coverage_result, indent=2) + "\n", encoding="utf-8"
)
print("wrote:", coverage_path)
