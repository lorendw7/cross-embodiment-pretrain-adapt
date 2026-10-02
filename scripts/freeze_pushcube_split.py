import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "docs/results/pushcube_formal_gate.json"
PANDA_MANIFEST = Path("/workspace/datasets/pushcube_panda_ee_valid/conversion_manifest.json")
XARM6_MANIFEST = Path("/workspace/datasets/pushcube_xarm6_ee_valid/conversion_manifest.json")
OUTPUT = ROOT / "docs/results/pushcube_split.json"

gate = json.loads(GATE.read_text(encoding="utf-8"))
panda = json.loads(PANDA_MANIFEST.read_text(encoding="utf-8"))
xarm6 = json.loads(XARM6_MANIFEST.read_text(encoding="utf-8"))
shared = sorted(gate["shared_valid_seeds"])
assert gate["admitted"] is True
assert len(shared) == len(set(shared)) == 207
print("shared:", len(shared), shared[:10])


target_rng = np.random.default_rng(0)
target_seeds = sorted(target_rng.choice(shared, 50, replace=False).tolist())
candidate_seeds = sorted(set(shared) - set(target_seeds))
source_rng = np.random.default_rng(0)
random_source_seeds = sorted(source_rng.choice(candidate_seeds, 50, replace=False).tolist())
assert len(target_seeds) == 50
assert len(candidate_seeds) == 157
assert len(random_source_seeds) == len(set(random_source_seeds)) == 50


def seed_to_index(manifest):
    seeds = manifest["source_episode_seeds"]
    assert len(seeds) == len(set(seeds))
    return {seed: index for index, seed in enumerate(seeds)}

panda_by_seed = seed_to_index(panda)
xarm6_by_seed = seed_to_index(xarm6)
target_indices = [panda_by_seed[seed] for seed in target_seeds]
candidate_indices = [xarm6_by_seed[seed] for seed in candidate_seeds]
random_source_indices = [xarm6_by_seed[seed] for seed in random_source_seeds]

result = {
    "version": 1,
    "task": "PushCube-v1",
    "target_split_seed": 0,
    "random_selection_seed": 0,
    "max_steps": 200,
    "evaluation_seed0": 10000,
    "evaluation_episodes": 50,
}


result.update({
    "panda_episode_indices": target_indices,
    "panda_episode_seeds": target_seeds,
    "xarm6_candidate_episode_indices": candidate_indices,
    "xarm6_candidate_episode_seeds": candidate_seeds,
    "xarm6_random_episode_indices": random_source_indices,
    "xarm6_random_episode_seeds": random_source_seeds,
})

assert set(target_seeds).isdisjoint(candidate_seeds)
assert set(random_source_seeds).issubset(candidate_seeds)
OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
loaded = json.loads(OUTPUT.read_text(encoding="utf-8"))
assert loaded == result
print("target:", len(target_seeds), target_seeds[:10])
print("candidate:", len(candidate_seeds), candidate_seeds[:10])
print("random:", len(random_source_seeds), random_source_seeds[:10])
print("saved:", OUTPUT)
