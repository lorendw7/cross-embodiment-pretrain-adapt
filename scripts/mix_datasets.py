"""Build a mixed LeRobotDataset: all of robot B's episodes plus a fraction of robot A's.

Core code (RESEARCH_PLAN.md section 3.0, Lesson 7 block 3). This file defines what
"B 100 % + A 30 %" means in this project (maintainer's decisions, 2026-09-03):

  - ratio is counted in EPISODES: n_source = round(ratio * n_target_episodes),
    e.g. 0.3 * 300 = 90 XArm6 episodes added to all 300 Panda episodes.
  - the source episodes are drawn from the SEEDS BOTH ROBOTS SHARE (296 of 300;
    the motion planner skipped seeds 51 for Panda and 87/140/254/279 for XArm6),
    so every added A episode is the same cube/goal placement B already has -
    embodiment is the only thing that changes. Pairing goes through
    episode_seed in ManiSkill's .json, never through the trajectory index,
    because index and seed diverge after the first skipped seed.
  - the draw is seeded (--seed) and recorded in <root>/mix.json together with
    the chosen episode indices and seeds, so every mix is reproducible.

Both per-robot datasets share one feature layout (state 7 / env 24 / action 7,
Lesson 7 blocks 2-3a), so mixing is plain episode concatenation: copy_episodes
reads each frame through LeRobotDataset and writes it with add_frame.

Tiers (block 4b, 2026-09-04): --target-episodes N uses only N of B's episodes
(a seeded draw) so a data-scarce target can be tested; A is then drawn only
among the seeds those N episodes use. Omitted = all 300 (tier 300).

Usage:
  python mix_datasets.py --target panda --source xarm6 --ratio 0.3 [--seed 0] [--target-episodes 50]
  -> <DATASETS>/mix_panda300_xarm6030_s0  (390 episodes / 30 329 frames, ~17 s)
     <DATASETS>/mix_panda050_xarm6030_s0  (50 + 15 episodes) with --target-episodes 50
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


DATASETS = "/workspace/datasets"
# identical layout for every robot since block 3a; the mixed dataset declares the same
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (7,), "names": None},
    "observation.environment_state": {"dtype": "float32", "shape": (24,), "names": None},
    "action": {"dtype": "float32", "shape": (7,), "names": None},
}
TASK = "pick up the cube and move it to the goal position"

# ManiSkill writes a .json next to each replayed h5; episodes[i]["episode_seed"] is
# the seed of traj_i == dataset episode i (verified frame by frame by verify_lerobot.py)
SEED_JSON = {
    "panda": "/workspace/demos/demos/PickCube-v1/motionplanning_300/trajectory.state.pd_ee_delta_pose.physx_cpu.json",
    "xarm6": "/workspace/demos/demos_xarm6/PickCube-v1/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.json",
}

E1_LISTS = Path(__file__).resolve().parents[1] / "docs/results/e1_episode_lists.json"

def load_e1_lists():
    """Load the version-controlled episode lists frozen for the E1 controls."""
    with open(E1_LISTS) as f:
        return json.load(f)

def e1_indices(cell):
    """Return (Panda target indices, XArm6 source indices) for one E1 cell."""
    lists = load_e1_lists()
    base = lists["panda_base_50"]["episode_indices"]
    new = lists["matched_new_50"]
    if cell == "panda100_matched":
        return base + new["panda_episode_indices"], []
    if cell == "panda050_xarm6_new_seed_50":
        return base, new["xarm6_episode_indices"]
    raise ValueError(f"unknown E1 cell: {cell}")

def load_target_indices(path, robot):
    """Load one robot's fixed episode-index list from a selection result."""
    data = json.loads(path.read_text())
    key = f"{robot}_episode_indices"
    if key not in data:
        raise ValueError(f"{path} does not contain {key}")
    indices = data[key]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{key} contains duplicates")
    return indices

def episode_seeds(robot):
    """Seed of every episode, in dataset order (index i -> seed of episode i)."""
    with open(SEED_JSON[robot]) as f:
        return [ep["episode_seed"] for ep in json.load(f)["episodes"]]

def open_dataset(name):
    """Open an existing dataset under DATASETS by name."""
    return LeRobotDataset(f"local/{name}", root=f"{DATASETS}/{name}")


def copy_episodes(src, dst, indices):
    """Append the given episodes of src to dst, frame by frame, one save_episode per episode."""
    for i in indices:
        a, b = src.meta.episodes[i]["dataset_from_index"], src.meta.episodes[i]["dataset_to_index"]  # [a, b) rows
        for j in range(a, b):
            item = src[j]
            dst.add_frame({
                "observation.state":
                item["observation.state"].numpy(),
                "observation.environment_state": item["observation.environment_state"].numpy(),
                "action": item["action"].numpy(),
                "task": TASK,
            })
        dst.save_episode()


def choose_episodes(target, source, ratio, rng_seed, target_episodes=None):
    """Two seeded draws: which target episodes to use, then which source episodes to add.

    Draw 1 (skipped when target_episodes is None or >= all, so the RNG state
    and therefore the tier-300 draw stay identical to the original mixes):
    target_episodes of B's episodes, uniformly without replacement.
    Draw 2: round(ratio * len(B used)) source episodes, only among the seeds
    B actually uses (same task instances, different embodiment), capped by how
    many of those seeds A has (A lacks 87/140/254/279).
    Returns (B indices, B seeds, A indices, A seeds); indices feed copy_episodes,
    seeds go to mix.json.
    """
    t_seeds, s_seeds = episode_seeds(target), episode_seeds(source)
    rng = np.random.default_rng(rng_seed)
    if target_episodes is None or target_episodes >= len(t_seeds):
        t_idx = list(range(len(t_seeds)))
    else:
        t_idx = sorted(rng.choice(len(t_seeds), size=target_episodes, replace=False).tolist())
    t_used = {t_seeds[i] for i in t_idx}
    shared = sorted(t_used & set(s_seeds))
    n = min(round(ratio * len(t_idx)), len(shared))
    chosen = set(rng.choice(shared, size=n, replace=False).tolist())
    s_idx = [i for i, s in enumerate(s_seeds) if s in chosen]  # seed -> source index
    return t_idx, sorted(t_used), s_idx, sorted(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=list(SEED_JSON))
    ap.add_argument("--source", required=True, choices=list(SEED_JSON))
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-episodes", type=int, default=None, help="use only this many of B's episodes (tier); default all")
    ap.add_argument("--source-indices", nargs="+", type=int, default=None,
                    help="use these source episode indices instead of a seeded draw")
    ap.add_argument(
        "--target-indices-json",
        type=Path,
        default=None,
        help="JSON file containing <target>_episode_indices"
    )
    ap.add_argument("--name", default=None)
    ap.add_argument("--e1-cell", choices=["panda100_matched", "panda050_xarm6_new_seed_50"],
                    help="use a frozen E1 episode list instead of drawing episodes")
    args = ap.parse_args()
    explicit_target_indices = None
    if args.target_indices_json is not None:
        explicit_target_indices = load_target_indices(
            args.target_indices_json,
            args.target
        )
        print("[mix] loaded target indices:", len(explicit_target_indices))

    if explicit_target_indices is not None and args.ratio != 0:
        ap.error("--target-indices-json requires --ratio 0")
    if explicit_target_indices is not None and args.source_indices is not None:
        ap.error("--target-indices-json and --source-indices cannot be used together")
    if explicit_target_indices is not None and args.e1_cell is not None:
        ap.error("--target-indices-json and --e1-cell cannot be used together")
    if explicit_target_indices is not None and args.target_episodes is not None:
        ap.error("--target-indices-json already fixes the target episode count")
    if args.e1_cell is not None and args.source_indices is not None:
        ap.error("--e1-cell and --source-indices cannot be used together")
    if args.e1_cell is not None and (args.target != "panda" or args.source != "xarm6"):
        ap.error("E1 cells require --target panda --source xarm6")

    # Fixed lists and fixed ratios keep the dataset contents and provenance in agreement.
    e1_ratios = {"panda100_matched": 0.0, "panda050_xarm6_new_seed_50": 1.0}
    if args.e1_cell is not None and args.ratio != e1_ratios[args.e1_cell]:
        ap.error(f"{args.e1_cell} requires --ratio {e1_ratios[args.e1_cell]:.1f}")


    tgt = open_dataset(f"pickcube_{args.target}_ee_300")
    src = open_dataset(f"pickcube_{args.source}_ee_300")
    if explicit_target_indices is not None:
        all_target_seeds = episode_seeds(args.target)
        t_idx = list(explicit_target_indices)
        if any(i < 0 or i >= len(all_target_seeds) for i in t_idx):
            ap.error("--target-indices-json contains an out-of-range index")
        t_seeds = [all_target_seeds[i] for i in t_idx]
        s_idx = []
        s_seeds = []
    elif args.source_indices is not None:
        t_idx, t_seeds, _, _ = choose_episodes(
            args.target, args.source, 0.0, args.seed, args.target_episodes
        )
        all_source_seeds = episode_seeds(args.source)
        s_idx = list(args.source_indices)
        if len(s_idx) != len(set(s_idx)):
            ap.error("--source-indices contains duplicates")
        if any(i < 0 or i >= len(all_source_seeds) for i in s_idx):
            ap.error("--source-indices contains an out-of-range index")
        expected_source = round(args.ratio * len(t_idx))
        if len(s_idx) != expected_source:
            ap.error(
                f"--source-indices has {len(s_idx)} entries; ratio requires {expected_source}"
            )
        s_seeds = [all_source_seeds[i] for i in s_idx]
    elif args.e1_cell is None:
        t_idx, t_seeds, s_idx, s_seeds = choose_episodes(args.target, args.source, args.ratio, args.seed, args.target_episodes)
    else:
        # Re-derive seeds from the raw metadata rather than trusting the frozen file twice.
        t_idx, s_idx = e1_indices(args.e1_cell)
        t_seeds = [episode_seeds(args.target)[i] for i in t_idx]
        s_seeds = [episode_seeds(args.source)[i] for i in s_idx]
    # e.g. mix_panda300_xarm6030_s0 (tier 300, 30 % XArm6) or mix_panda050_xarm6100_s0
    name = args.name or args.e1_cell or f"mix_{args.target}{len(t_idx):03d}_{args.source}{round(args.ratio * 100):03d}_s{args.seed}"
    root = f"{DATASETS}/{name}"
    if Path(root).exists():
        shutil.rmtree(root)
    print(f"[mix] {name}: {len(t_idx)} {args.target} episodes + {len(s_idx)} {args.source} episodes")

    robot_type = args.target if len(s_idx) == 0 else f"{args.target}+{args.source}"
    ds = LeRobotDataset.create(repo_id=f"local/{name}", fps=20, features=FEATURES, root=root,
                               robot_type=robot_type, use_videos=False)
    copy_episodes(tgt, ds, t_idx)  # B: all episodes, or the drawn tier subset
    copy_episodes(src, ds, s_idx)  # A: the drawn subset among B's seeds
    ds.finalize()

    # provenance record: what this mix is, so it can be cited and reproduced later
    spec = {"target": args.target, "source": args.source, "e1_cell": args.e1_cell,
            "explicit_source_indices": args.source_indices is not None, "ratio": args.ratio, "rng_seed": args.seed,
            "target_episodes": len(t_idx), "target_episode_indices": t_idx, "target_episode_seeds": t_seeds,
            "source_episodes": len(s_idx), "source_episode_indices": s_idx, "source_episode_seeds": s_seeds,
            "total_episodes": ds.num_episodes, "total_frames": ds.num_frames}
    with open(f"{root}/mix.json", "w") as f:
        json.dump(spec, f, indent=2)
    print(f"[mix] wrote {root}: {ds.num_episodes} episodes / {ds.num_frames} frames")


if __name__ == "__main__":
    main()
