"""Lesson 5: roll a trained Diffusion Policy out in ManiSkill and count successes.

Training loss says how well the network fits the demonstration frames. It says
nothing about what happens when the policy has to live with its own mistakes:
one small error puts the arm somewhere the demos never visited, the next
observation is out of distribution, and errors compound. Only a closed-loop
rollout measures that, so the paper's metric is success rate over N seeded
episodes - and this script is where that number comes from.

Open book vs. closed book. Nothing in the code distinguishes them: the reset
seed decides where the cube and goal spawn, and the ten training demos were
recorded with seeds 0-9 (see trajectory.json next to the demos). So
`--seed0 0 --episodes 10` re-examines the policy on the exact layouts it was
trained on (open book: did it memorise?), while the default `--seed0 10000`
asks about layouts it has never seen (closed book: did it learn?). Only the
closed-book number goes in the paper.

`--torch-seed` fixes the diffusion sampling noise, so the same checkpoint and
seeds reproduce episode by episode; without it the open-book score on this
checkpoint wandered between 5/10 and 8/10 across runs.

Result on the 2000-step / 10-demo checkpoint (2026-09-03, torch seed 0):
open book 5/10, closed book 1/20. Together with the teacher-forced check
(arm-joint error 0.008 rad) this says the plumbing is right and the policy has
memorised rather than generalised - expected with 10 demos. The one closed-book
success (seed 10011, 41 steps) is a layout that happens to be close to a
training one.

Output: one row per episode, a summary line, and
<checkpoint>/../eval_seed<seed0>_n<episodes>.json with every row and all
arguments, so open- and closed-book results never overwrite each other.

Shared space (Lesson 7, 2026-09-03). The policy is trained on the shared
observation / action layout (state = tcp_pose 7, env_state = 24 extras with the
tcp quaternion in canonical sign; action = pd_ee_delta_pose 6 + gripper with
1 = open / 0 = closed), so the exam must speak the same language: the env runs
in pd_ee_delta_pose for the chosen --robot, obs_to_batch rebuilds the exact
features the converter wrote (same canonical_quat), and the gripper command is
mapped back to the robot's native convention (to_native) before env.step.
--dry-run builds the env, resets once and prints obs / action dims without a
checkpoint - use it to check the exam paper before grading the student.

Run (LeRobot venv in WSL; mani_skill is installed there too):
  wsl.exe -d Ubuntu-22.04 -- /workspace/.venv/bin/python \
      /workspace/code/scripts/eval_dp.py \
      --robot {panda,xarm6} --checkpoint <run>/lerobot/checkpoints/<step>/pretrained_model [--episodes 50] [--seed0 10000]
"""
import os

# WSL has no NVIDIA Vulkan driver; point SAPIEN at the CPU (lavapipe) renderer.
# Must run before `import mani_skill` - SAPIEN reads these at import time.
# setdefault keeps a value already set by the shell (e.g. a real driver in the cloud).
os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
os.environ.setdefault("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
import argparse
import json
import time
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
import mani_skill.envs  # noqa: F401  registers ManiSkill tasks with gym
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

from action_space import canonical_quat, to_native

# robot_uids is ManiSkill's agent name. n_robot is where task extras begin in
# the flat state vector (2 * joint count).
ROBOTS = {
    "panda": {"robot_uids": "panda", "n_robot": 18},
    "xarm6": {"robot_uids": "xarm6_robotiq", "n_robot": 24},
}
TASKS = {
    "pickcube": {
        "env_id": "PickCube-v1", "n_extra": 24,
        "tcp_start": 1, "quat_start": 4, "default_max_steps": 100,
    },
    "pushcube": {
        "env_id": "PushCube-v1", "n_extra": 17,
        "tcp_start": 0, "quat_start": 3, "default_max_steps": 200,
    },
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--robot", required=True, choices=list(ROBOTS))
    p.add_argument("--task", choices=list(TASKS), default="pickcube")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed0", type=int, default=10_000)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--torch-seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def make_env(task, robot, max_steps):
    # Same obs_mode / sim_backend the demos were recorded with, and the SHARED
    # control mode the policy was trained in: a different configuration would be
    # a different exam.
    return gym.make(TASKS[task]["env_id"], obs_mode="state", control_mode="pd_ee_delta_pose",
                    robot_uids=ROBOTS[robot]["robot_uids"], sim_backend="physx_cpu", render_backend="cpu",
                    max_episode_steps=max_steps, num_envs=1)


def load_policy(checkpoint, device):
    policy = DiffusionPolicy.from_pretrained(checkpoint)
    policy.to(device).eval()
    # The network was trained on MIN_MAX-normalised numbers. `pre` normalises the
    # observation with the stats stored in the checkpoint; `post` un-normalises the
    # action back to joint radians. Skip `post` and the arm is driven to its limits
    # with no error raised.
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def obs_to_batch(obs, n_robot, task):
    # Rebuild exactly what the converter wrote: the 24 task extras with the tcp
    # quaternion in canonical sign; state = tcp_pose = extras[1:8], env = all 24.
    # Proprioception (obs[:n_robot]) is dropped, as in the datasets.
    config = TASKS[task]
    extras = np.asarray(obs, dtype=np.float32).reshape(-1)[n_robot:].copy()
    if len(extras) != config["n_extra"]:
        raise ValueError(
            f"{task}: expected {config['n_extra']} task-state values, got {len(extras)}"
        )
    q = config["quat_start"]
    extras[q:q + 4] = canonical_quat(extras[q:q + 4])
    extras = torch.as_tensor(extras).reshape(1, -1)
    tcp = config["tcp_start"]
    return {
        "observation.state": extras[:, tcp:tcp + 7],
        "observation.environment_state": extras,
    }


def run_episode(env, policy, pre, post, task, robot, seed, max_steps):
    obs, info = env.reset(seed=seed)  # same seed -> same cube and goal placement
    policy.reset()  # clear the cached observations / action chunk of the previous episode
    success_once = False
    for step in range(max_steps):
        batch = pre(obs_to_batch(obs, ROBOTS[robot]["n_robot"], task))
        with torch.inference_mode():
            # select_action re-plans every n_action_steps (8) and serves cached
            # actions in between, so a 100-step episode runs the U-Net ~13 times.
            action = post(policy.select_action(batch))
        a = action[0].cpu().numpy()
        a[-1] = to_native(robot, a[-1])  # shared 1 open / 0 closed -> this robot's native gripper command
        obs, reward, terminated, truncated, info = env.step(a)
        success_once |= bool(info["success"])  # object at goal AND robot static
        if terminated or truncated:  # env terminates on success; truncates at max_steps
            break
    return success_once, bool(info["success"]), step + 1



def main():
    args = parse_args()
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else TASKS[args.task]["default_max_steps"]
    )
    if args.dry_run:
        env = make_env(args.task, args.robot, max_steps)
        obs, _ = env.reset(seed=args.seed0)
        n = ROBOTS[args.robot]["n_robot"]
        tcp = TASKS[args.task]["tcp_start"]
        print(f"[dry-run] task={args.task} robot={args.robot} obs dim={np.asarray(obs).size} action dim={env.action_space.shape[-1]} tcp_pos={np.round(np.asarray(obs).reshape(-1)[n + tcp:n + tcp + 3], 3)}")
        env.close()
        return
    torch.manual_seed(args.torch_seed)
    policy, pre, post = load_policy(args.checkpoint, args.device)
    env = make_env(args.task, args.robot, max_steps)
    rows = []
    t0 = time.time()
    for i in range(args.episodes):
        seed = args.seed0 + i
        once, at_end, length = run_episode(
            env, policy, pre, post, args.task, args.robot, seed, max_steps
        )
        rows.append({
            "seed": seed,
            "success_once": once,
            "success_at_end": at_end,
            "length": length,
        })
        print(f"seed {seed}: success_once={once}, success_at_end={at_end}, length={length}")
    env.close()
    n = len(rows)
    rate_once = sum(r["success_once"] for r in rows) / n
    rate_at_end = sum(r["success_at_end"] for r in rows) / n
    print(f"success_once={rate_once:.3f}, success_at_end={rate_at_end:.3f}, {n} episodes in {time.time() - t0:.1f}s")
    out = args.checkpoint.parent / f"eval_seed{args.seed0}_n{n}.json"
    out.write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "task": args.task,
        "robot": args.robot,
        "episodes": n,
        "seed0": args.seed0,
        "max_steps": max_steps,
        "torch_seed": args.torch_seed,
        "device": args.device,
        "success_once": rate_once,
        "success_at_end": rate_at_end,
        "rows": rows,
    }, indent=2))
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
