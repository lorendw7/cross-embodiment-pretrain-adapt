"""Freeze four PushCube XArm6 source selections before policy evaluation."""

import json
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path(__file__).resolve().parents[1]
DATASETS = Path("/workspace/datasets")
SPLIT_PATH = ROOT / "docs/results/pushcube_split.json"
OUTPUT_PATH = ROOT / "docs/results/pushcube_selector_selections.json"
SELECT_COUNT = 50
SHORTLIST_SIZE = 100
RANDOM_SEED = 0


def load_dataset(name):
    return LeRobotDataset(f"local/{name}", root=DATASETS / name)


def episode_features(dataset, episode_index):
    episode = dataset.meta.episodes[episode_index]
    frames = range(episode["dataset_from_index"], episode["dataset_to_index"])
    environment = np.stack([
        dataset[index]["observation.environment_state"].numpy()
        for index in frames
    ])
    return environment[:, :3], environment[0, 10:13], environment[0, 7:10]


def resample_path(path, count=32):
    old_time = np.linspace(0.0, 1.0, len(path))
    new_time = np.linspace(0.0, 1.0, count)
    columns = [np.interp(new_time, old_time, path[:, axis]) for axis in range(3)]
    return np.stack(columns, axis=1)


def dtw_distance(a, b):
    costs = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    rows, cols = costs.shape
    total = np.full((rows + 1, cols + 1), np.inf)
    total[0, 0] = 0.0
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            previous = min(total[i - 1, j], total[i, j - 1], total[i - 1, j - 1])
            total[i, j] = costs[i - 1, j - 1] + previous
    return float(total[-1, -1] / max(rows, cols))


def coverage_matrix(cubes, goals, paths):
    scenes = np.concatenate([cubes, goals], axis=1)
    scene_std = scenes.std(axis=0)
    varying = scene_std > 1e-6
    scaled = (scenes[:, varying] - scenes[:, varying].mean(axis=0)) / scene_std[varying]
    centered = paths - paths[:, :1, :]
    scene_distances = np.linalg.norm(scaled[:, None] - scaled[None, :], axis=2)
    path_distances = np.linalg.norm(centered[:, None] - centered[None, :], axis=3).mean(axis=2)
    upper = np.triu_indices(len(scenes), k=1)
    scene_scale = float(np.median(scene_distances[upper]))
    path_scale = float(np.median(path_distances[upper]))
    combined = 0.5 * scene_distances / scene_scale + 0.5 * path_distances / path_scale
    assert np.allclose(combined, combined.T)
    assert np.allclose(np.diag(combined), 0.0)
    return combined, scene_scale, path_scale


def greedy_k_center(distances, count):
    selected = [int(np.argmin(distances.mean(axis=1)))]
    while len(selected) < count:
        nearest = distances[:, selected].min(axis=1)
        nearest[selected] = -np.inf
        selected.append(int(np.argmax(nearest)))
    return selected


def freeze_output(result):
    if OUTPUT_PATH.exists():
        existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        if existing != result:
            raise SystemExit(f"frozen output differs: {OUTPUT_PATH}")
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    candidate_indices = split["xarm6_candidate_episode_indices"]
    candidate_seeds = split["xarm6_candidate_episode_seeds"]
    target_indices = split["panda_episode_indices"]
    assert len(candidate_indices) == len(candidate_seeds) == 157
    assert len(set(candidate_indices)) == 157
    assert len(target_indices) == len(set(target_indices)) == 50

    xarm6 = load_dataset("pushcube_xarm6_ee_valid")
    panda = load_dataset("pushcube_panda_ee_valid")
    source_features = [episode_features(xarm6, index) for index in candidate_indices]
    target_paths = [episode_features(panda, index)[0] for index in target_indices]
    tcp_paths = [item[0] for item in source_features]
    cubes = np.stack([item[1] for item in source_features])
    goals = np.stack([item[2] for item in source_features])
    paths = np.stack([resample_path(path) for path in tcp_paths])

    scores = []
    for position, source_path in enumerate(tcp_paths):
        distances = [dtw_distance(source_path[1:], target[1:]) for target in target_paths]
        scores.append({
            "source_episode_index": candidate_indices[position],
            "source_episode_seed": candidate_seeds[position],
            "score": float(min(distances)),
        })
    ranked = sorted(scores, key=lambda item: item["score"])
    closest = [item["source_episode_index"] for item in ranked[:SELECT_COUNT]]
    shortlist = [item["source_episode_index"] for item in ranked[:SHORTLIST_SIZE]]

    full_distances, full_scene_scale, full_path_scale = coverage_matrix(cubes, goals, paths)
    full_order = greedy_k_center(full_distances, SELECT_COUNT)
    coverage = [candidate_indices[position] for position in full_order]
    index_to_position = {index: position for position, index in enumerate(candidate_indices)}
    shortlist_positions = [index_to_position[index] for index in shortlist]
    short_distances, short_scene_scale, short_path_scale = coverage_matrix(
        cubes[shortlist_positions], goals[shortlist_positions], paths[shortlist_positions]
    )
    short_order = greedy_k_center(short_distances, SELECT_COUNT)
    shortlist_coverage_order = [shortlist[position] for position in short_order]
    shortlist_coverage = sorted(shortlist_coverage_order)
    rng = np.random.default_rng(RANDOM_SEED)
    random_positions = rng.choice(SHORTLIST_SIZE, SELECT_COUNT, replace=False)
    shortlist_random = sorted(shortlist[position] for position in random_positions)

    seed_by_index = dict(zip(candidate_indices, candidate_seeds))
    methods = {
        "closest_dtw": closest,
        "coverage": coverage,
        "dtw_shortlist_random": shortlist_random,
        "dtw_shortlist_coverage": shortlist_coverage,
    }
    for name, indices in methods.items():
        assert len(indices) == len(set(indices)) == SELECT_COUNT, name
        assert set(indices).issubset(candidate_indices), name
    result = {
        "version": 1,
        "task": "PushCube-v1",
        "candidate_episode_indices": candidate_indices,
        "target_episode_indices": target_indices,
        "dtw_scores_ascending": ranked,
        "dtw_shortlist_episode_indices": shortlist,
        "shortlist_random_seed": RANDOM_SEED,
        "coverage": {
            "path_points": 32,
            "scene_weight": 0.5,
            "path_weight": 0.5,
            "full_scene_scale": full_scene_scale,
            "full_path_scale": full_path_scale,
            "shortlist_scene_scale": short_scene_scale,
            "shortlist_path_scale": short_path_scale,
            "full_selection_order": coverage,
            "shortlist_selection_order": shortlist_coverage_order,
        },
        "methods": {
            name: {
                "episode_indices": indices,
                "episode_seeds": [seed_by_index[index] for index in indices],
            }
            for name, indices in methods.items()
        },
    }
    freeze_output(result)
    print("wrote", OUTPUT_PATH)
    for name, selection in result["methods"].items():
        print(name, len(selection["episode_indices"]), selection["episode_indices"][:5])


if __name__ == "__main__":
    main()
