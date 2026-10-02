"""Generate motion-planning demonstrations for one robot, in WSL, on the CPU.

Infrastructure script (RESEARCH_PLAN.md §3.0). ManiSkill ships hand-written
motion-planning solutions for PickCube-v1 (and a few other tasks) for panda,
xarm6 and so100 under mani_skill.examples.motionplanning.<robot>.run. This
wrapper makes them run in WSL, which needs two things the stock scripts do not
do:

  1. CPU (lavapipe) rendering - WSL exposes CUDA but no NVIDIA Vulkan driver, and
     the stock run.py creates the env with render_mode="rgb_array". The env var
     lines below pick the software Vulkan driver, and the monkey-patch forces
     render_backend="cpu" on every env (same trick as replay_state.py).
  2. numpy < 2. mplib 0.1.1 (the planner mani_skill pins) segfaults inside
     mplib.Planner.__init__ under numpy 2.x - reproduced with numpy 2.2.6 and
     2.4.6, python 3.11 and 3.12. It runs fine with numpy 1.26.4. So this script
     must run from the dedicated venv ~/mp-sandbox/.venv (python 3.11, numpy<2,
     CPU torch, mani_skill 3.0.1); see docs/environment-setup.md §2.1 for the
     three-line recipe. Do NOT downgrade numpy in the LeRobot venv.

Usage (any run.py flag after the robot name is passed through):
  wsl.exe -d Ubuntu-22.04 -- ~/mp-sandbox/.venv/bin/python \
      /workspace/code/scripts/gen_demos.py \
      xarm6 -e PickCube-v1 -n 300 --only-count-success -b cpu \
      --record-dir ~/.maniskill/demos_xarm6 --traj-name trajectory

Output: <record-dir>/<env-id>/motionplanning/<traj-name>.h5 + .json, recorded
with obs_mode="none" (no observations - just actions and env states). Replay
them with scripts/replay_state.py to get the state observations the converter
needs (-o state -c pd_joint_pos -b physx_cpu --save-traj), exactly as was done
for the official Panda demos.

Speed (2026-09-03, WSL, single process): ~5 trajectories/s for panda; the
planner succeeds on essentially every seed, so -n 300 takes about a minute.
"""
import os

os.environ.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")
os.environ.setdefault("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json")

import importlib
import sys

import numpy as np

if int(np.__version__.split(".")[0]) >= 2:
    sys.exit(f"[gen_demos] numpy {np.__version__} detected - mplib 0.1.1 segfaults under numpy 2.x. "
             f"Run this with ~/mp-sandbox/.venv/bin/python (numpy<2).")

import mani_skill.envs.sapien_env as sapien_env

_orig_init = sapien_env.BaseEnv.__init__


def _patched_init(self, *args, **kwargs):
    kwargs["render_backend"] = "cpu"
    _orig_init(self, *args, **kwargs)


sapien_env.BaseEnv.__init__ = _patched_init

ROBOTS = ("panda", "xarm6", "so100")
if len(sys.argv) < 2 or sys.argv[1] not in ROBOTS:
    sys.exit(f"usage: gen_demos.py <{'|'.join(ROBOTS)}> [run.py args...]")
robot = sys.argv.pop(1)
run = importlib.import_module(f"mani_skill.examples.motionplanning.{robot}.run")
run.main(run.parse_args())
