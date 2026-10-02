"""Build a broad-coverage XArm6 pretraining subset.

Core research code under construction. The current stage freezes the same 249
eligible episodes used by E3 and standardizes initial object and goal positions.
"""

from pathlib import Path
import json
import h5py
import numpy as np


root = Path(__file__).resolve().parents[1]
scores = json.loads((root / "docs/results/dtw_scores.json").read_text())

candidate_indices = sorted(row["source_episode_index"] for row in scores["scores_ascending"])
assert len(candidate_indices) == len(set(candidate_indices)) == 249
print(len(candidate_indices), candidate_indices[:5])

XARM6_H5 = Path("/workspace/demos/demos_xarm6/PickCube-v1/motionplanning/trajectory.state.pd_joint_pos.physx_cpu.h5")

N_EXTRA = 24


def episode_positions(file, index):
    """Return initial cube and goal xyz positions for one raw episode."""
    obs = file[f"traj_{index}"]["obs"][:]
    n_robot = (obs.shape[1] - N_EXTRA) // 2
    extras = obs[:, 2 * n_robot:]
    return {
        "cube": extras[0, 11:14],
        "goal": extras[0, 8:11],
        "tcp": extras[:, 1:4],
    }

def resample_path(path, count=32):
    old_time = np.linspace(0.0, 1.0, len(path))
    new_time = np.linspace(0.0, 1.0, count)
    columns = [
        np.interp(new_time, old_time, path[:, axis]) for axis in range(3)
    ]
    return np.stack(columns, axis=1)

with h5py.File(XARM6_H5) as file:
    features = [episode_positions(file, index) for index in candidate_indices]
cube_positions = np.stack([item["cube"] for item in features])
goal_positions = np.stack([item["goal"] for item in features])
print(cube_positions.shape, goal_positions.shape)
print(np.round(cube_positions[0], 4))
print(np.round(goal_positions[0], 4))

scene_features = np.concatenate([cube_positions, goal_positions], axis=1)
print("scene shape:", scene_features.shape)
print("first scene:", np.round(scene_features[0], 4))

scene_mean = scene_features.mean(axis=0)
scene_std = scene_features.std(axis=0)
varying = scene_std > 1e-6
scaled_scenes = (scene_features[:, varying] - scene_mean[varying]) / scene_std[varying]
print("varying:", varying)
print("scaled mean:", np.round(scaled_scenes.mean(axis=0), 4))
print("scaled std:", np.round(scaled_scenes.std(axis=0), 4))

tcp_paths = np.stack([resample_path(item["tcp"]) for item in features])
centered_paths = tcp_paths - tcp_paths[:, :1, :]
print("tcp paths:", tcp_paths.shape)
print("first centered start:", np.round(centered_paths[0, 0], 4))
print("first centered end:", np.round(centered_paths[0, -1], 4))


scene_differences = scaled_scenes[:, None, :] - scaled_scenes[None, :, :]
scene_distances = np.linalg.norm(scene_differences, axis=2)
print("scene distances:", scene_distances.shape)
print("scene self:", round(float(scene_distances[0, 0]), 4))
print("scene pair 0-1:", round(float(scene_distances[0, 1]), 4))


path_differences = centered_paths[:, None] - centered_paths[None, :]
path_distances = np.linalg.norm(path_differences, axis=3).mean(axis=2)
print("path distances:", path_distances.shape)
print("path self:", round(float(path_distances[0, 0]), 4))
print("path pair 0-1:", round(float(path_distances[0, 1]), 4))

upper = np.triu_indices(len(candidate_indices), k=1)
scene_scale = np.median(scene_distances[upper])
path_scale = np.median(path_distances[upper])
print("scales:", round(float(scene_scale), 4), round(float(path_scale), 4))


SCENE_WEIGHT = 0.5
PATH_WEIGHT = 1.0 - SCENE_WEIGHT
coverage_distances = SCENE_WEIGHT * scene_distances / scene_scale
coverage_distances += PATH_WEIGHT * path_distances / path_scale
print("coverage shape:", coverage_distances.shape)
print("coverage self:", round(float(coverage_distances[0, 0]), 4))
print("coverage pair 0-1:", round(float(coverage_distances[0, 1]), 4))
print("symmetric:", np.allclose(coverage_distances, coverage_distances.T))

mean_distances = coverage_distances.mean(axis=1)
first_position = int(np.argmin(mean_distances))
selected_positions = [first_position]
print("first position:", first_position)
print("first episode:", candidate_indices[first_position])

while len(selected_positions) < 50:
    nearest = coverage_distances[:, selected_positions].min(axis=1)
    nearest[selected_positions] = -np.inf
    next_position = int(np.argmax(nearest))
    selected_positions.append(next_position)

selected_indices = [candidate_indices[p] for p in selected_positions]
print("selected count:", len(selected_indices))
print("first five episodes:", selected_indices[:5])

result = {
    "version": 1,
    "method": "greedy_k_center",
    "candidate_count": len(candidate_indices),
    "selected_count": len(selected_indices),
    "scene_weight": SCENE_WEIGHT,
    "path_weight": PATH_WEIGHT,
    "xarm6_episode_indices": selected_indices,
}

output_path = root / "docs/results/coverage_selection.json"
output_path.write_text(json.dumps(result, indent=2) + "\n")
loaded = json.loads(output_path.read_text())
print("wrote:", output_path)
print("saved count:", len(loaded["xarm6_episode_indices"]))

assert len(selected_indices) == 50
assert len(set(selected_indices)) == 50
assert set(selected_indices).issubset(candidate_indices)
assert loaded["xarm6_episode_indices"] == selected_indices
print("structure checks: passed")

selected_nearest = coverage_distances[:, selected_positions].min(axis=1)
rng = np.random.default_rng(0)
random_positions = rng.choice(len(candidate_indices), 50, replace=False)
random_nearest = coverage_distances[:, random_positions].min(axis=1)
print("coverage mean:", round(float(selected_nearest.mean()), 4))
print("random mean:", round(float(random_nearest.mean()), 4))
print("coverage worst:", round(float(selected_nearest.max()), 4))
print("random worst:", round(float(random_nearest.max()), 4))
