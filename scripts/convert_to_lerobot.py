"""Convert replayed PickCube or PushCube demos to LeRobotDataset v3.0.

Input trajectories must use ``obs_mode=state`` and
``control_mode=pd_ee_delta_pose``.  Both tasks keep only task-space inputs:
the 7-D TCP pose as ``observation.state`` and the full task-specific extras as
``observation.environment_state`` (24-D PickCube, 17-D PushCube).  Robot joint
positions and velocities are deliberately dropped because their meanings differ
across embodiments.  Actions share six EE delta dimensions plus a gripper value
mapped to 1=open and 0=closed.

``--max-steps`` optionally keeps only successful trajectories no longer than a
frozen horizon.  Filtering is re-derived from the JSON sidecar and recorded in
``conversion_manifest.json`` so every output episode remains traceable to its
source trajectory and reset seed.  The independent verifiers do not import this
module or trust that manifest.
"""
import argparse
import json
import shutil
from pathlib import Path

import h5py
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from action_space import canonical_quat, to_shared

ROBOTS = {
    "panda": {
        "n_robot": 18,
        "robot_type": "panda",
    },
    "xarm6": {
        "n_robot": 24,
        "robot_type": "xarm6_robotiq",
    },
}
TASKS = {
    "pickcube": {
        "env_id": "PickCube-v1",
        "sources": {
            "panda": "/workspace/demos/demos/PickCube-v1/motionplanning_300/trajectory.state.pd_ee_delta_pose.physx_cpu.h5",
            "xarm6": "/workspace/demos/demos_xarm6/PickCube-v1/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.h5",
        },
        "n_extra": 24,
        "tcp_start": 1,
        "instruction": "pick up the cube and move it to the goal position",
        "default_count": "300",
    },
    "pushcube": {
        "env_id": "PushCube-v1",
        "sources": {
            "panda": "/workspace/demos/pushcube_feasibility_panda20/PushCube-v1/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.h5",
            "xarm6": "/workspace/demos/pushcube_feasibility_xarm6_20/PushCube-v1/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.h5",
        },
        "n_extra": 17,
        "tcp_start": 0,
        "instruction": "push the cube to the goal position",
        "default_count": "pilot",
    },
}
DATASETS = "/workspace/datasets"
ACTION_DIM = 7   # shared EE action: dpos 3 + drot 3 + gripper 1
STATE_DIM = 7    # shared observation.state: tcp_pose (pos 3 + quat 4), extras[1:8]
OVERWRITE = True  # True: delete an existing ROOT and rebuild it from scratch

ap = argparse.ArgumentParser()
ap.add_argument("--robot", required=True, choices=list(ROBOTS))
ap.add_argument("--task", choices=list(TASKS), default="pickcube")
ap.add_argument("--src", type=Path)
ap.add_argument("--name", default=None)
ap.add_argument("--max-steps", type=int)
args = ap.parse_args()

ROBOT = args.robot
TASK_CONFIG = TASKS[args.task]
SRC = args.src or Path(TASK_CONFIG["sources"][ROBOT])
N_ROBOT = ROBOTS[ROBOT]["n_robot"]
N_EXTRA = TASK_CONFIG["n_extra"]
TCP_START = TASK_CONFIG["tcp_start"]
TASK = TASK_CONFIG["instruction"]
NAME = args.name or f"{args.task}_{ROBOT}_ee_{TASK_CONFIG['default_count']}"
ROOT = f"{DATASETS}/{NAME}"
REPO_ID = f"local/{NAME}"
print(f"[convert] task={args.task} robot={ROBOT} src={SRC}")
print(f"[convert] root={ROOT} n_robot={N_ROBOT}")


FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": None},
    "observation.environment_state": {"dtype": "float32", "shape": (N_EXTRA,), "names": None},
    "action":            {"dtype": "float32", "shape": (ACTION_DIM,),  "names": None},
}

if Path(ROOT).exists():
    if OVERWRITE:
        print(f"[convert] OVERWRITE=True - removing existing dataset at {ROOT}")
        shutil.rmtree(ROOT)
    else:
        raise SystemExit(
            f"Dataset already exists at {ROOT}\n"
            f"Set OVERWRITE=True in this script to rebuild it, "
            f"or remove it manually:  rm -rf {ROOT}"
        )

ds = LeRobotDataset.create(
    repo_id=REPO_ID, fps=20, features=FEATURES,
    root=ROOT, robot_type=ROBOTS[ROBOT]["robot_type"], use_videos=False,
)

source_rows = None
metadata_path = SRC.with_suffix(".json")
if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text())
    if metadata["env_info"]["env_id"] != TASK_CONFIG["env_id"]:
        raise SystemExit(
            f"source task is {metadata['env_info']['env_id']}, expected {TASK_CONFIG['env_id']}"
        )
    source_rows = {int(row["episode_id"]): row for row in metadata["episodes"]}

with h5py.File(SRC, "r") as f:
    all_traj_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
    selected_traj_names = []
    for traj_name in all_traj_names:
        source_id = int(traj_name.split("_")[1])
        row = source_rows[source_id] if source_rows is not None else None
        if args.max_steps is not None:
            if row is None:
                raise SystemExit("--max-steps requires the JSON sidecar next to --src")
            if not row["success"] or row["elapsed_steps"] > args.max_steps:
                continue
        selected_traj_names.append(traj_name)

    if not selected_traj_names:
        raise SystemExit("no source trajectories passed the conversion filter")

    for traj_name in selected_traj_names:
        # read the whole episode at once: per-frame h5 access is slow
        obs = f[traj_name]["obs"][:]
        actions = f[traj_name]["actions"][:]
        actions[:, -1] = to_shared(ROBOT, actions[:, -1])  # native gripper -> 1 open / 0 closed
        # Task extras with the tcp quaternion put in canonical sign;
        # both observation features are sliced from this one array so they agree
        extras = obs[:, N_ROBOT:].copy()
        quat_start = TCP_START + 3
        extras[:, quat_start:quat_start + 4] = canonical_quat(
            extras[:, quat_start:quat_start + 4]
        )
        assert extras.shape[1] == N_EXTRA, (
            f"{traj_name}: expected {N_EXTRA} task extras, got {extras.shape[1]}"
        )
        assert len(obs) == len(actions) + 1, (
            f"{traj_name}: expected len(obs) == len(actions) + 1, "
            f"got obs={len(obs)} actions={len(actions)}"
        )
        for t in range(len(actions)):
            ds.add_frame({
                "observation.state": extras[t, TCP_START:TCP_START + STATE_DIM],
                "observation.environment_state": extras[t],
                "action": actions[t],
                "task": TASK
            })
        ds.save_episode()

ds.finalize()

manifest = {
    "version": 1,
    "task": args.task,
    "robot": ROBOT,
    "source_h5": str(SRC),
    "max_steps": args.max_steps,
    "source_trajectories": selected_traj_names,
    "source_episode_ids": [int(name.split("_")[1]) for name in selected_traj_names],
    "source_episode_seeds": [
        int(source_rows[int(name.split("_")[1])]["episode_seed"])
        for name in selected_traj_names
    ] if source_rows is not None else None,
}
(Path(ROOT) / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"[convert] wrote {len(selected_traj_names)} episodes and conversion_manifest.json")
