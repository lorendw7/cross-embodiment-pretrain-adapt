"""Launch a LeRobot Diffusion Policy training run on a local LeRobotDataset.

Infrastructure script (see RESEARCH_PLAN.md §3.0): it does not decide anything
scientific. It turns a handful of named choices into the exact `lerobot-train`
command line, records that command and the git commit next to the run so any
checkpoint can be traced back to the code and data that produced it, and then
hands over to `lerobot-train` (LeRobot 0.6.1, which bundles Diffusion Policy).

The scientific choices - horizon, n_action_steps, n_obs_steps, seed, steps -
are arguments here on purpose: the maintainer sets them per run and the values
land in launch.json, so a run never depends on defaults hidden in this file.

Requirements on the dataset (LeRobot's DiffusionPolicy refuses otherwise):
  - `observation.state`             robot proprioception  (required)
  - `observation.environment_state` and/or an image key   (at least one)
  - `action`
A dataset with only `observation.state` cannot be trained: split the ManiSkill
state into robot part + task-extras part when converting.

Run from Windows (the LeRobot venv lives in WSL):
  wsl.exe -d Ubuntu-22.04 -- /workspace/.venv/bin/python \
      /workspace/code/scripts/train_dp.py \
      --dataset-root /workspace/datasets/<name> --run-name <run> [--dry-run]

Start a new adaptation run from pretrained policy weights with
`--init-checkpoint <pretrained_model>`. This loads policy weights but creates a
new optimizer, scheduler, step counter, data order, and run directory. Use
`--resume` only to continue the same interrupted run; the two flags are
mutually exclusive.

Run layout (default runs-dir: /workspace/runs - a Linux path, because writing
many small checkpoint files onto /mnt/d through the WSL bridge is slow):
  <runs-dir>/<run-name>/launch.json     what was launched (args, git commit, command)
  <runs-dir>/<run-name>/train.log       full lerobot-train output
  <runs-dir>/<run-name>/lerobot/        lerobot-train's own output_dir:
      checkpoints/<step>/pretrained_model/   model + train_config.json
      checkpoints/last -> <step>             symlink to the newest checkpoint
`lerobot-train` insists on creating its output_dir itself, hence the sub-folder.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True, type=Path,
                   help="LeRobotDataset directory (contains meta/info.json)")
    p.add_argument("--repo-id", default=None,
                   help="dataset repo_id; default: 'local/<dataset dir name>' (never touches the Hub)")
    p.add_argument("--run-name", required=True, help="run directory name under --runs-dir")
    p.add_argument("--runs-dir", type=Path, default=Path(os.environ.get("RUNS_DIR", "/workspace/runs")).expanduser())
    # --- scientific choices (recorded in launch.json) ---
    p.add_argument("--steps", type=int, default=20_000, help="optimizer steps")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--horizon", type=int, default=16,
                   help="action sequence length the diffusion model predicts (frames)")
    p.add_argument("--n-action-steps", type=int, default=8,
                   help="how many of the predicted actions are executed before re-planning")
    p.add_argument("--n-obs-steps", type=int, default=2, help="observation frames fed to the policy")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="pretrained_model directory used to initialize a new run",
    )
    # --- bookkeeping ---
    p.add_argument("--save-freq", type=int, default=5_000, help="checkpoint every N steps (and at the end)")
    p.add_argument("--log-freq", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="continue the run in --runs-dir/--run-name")
    p.add_argument("--overwrite", action="store_true", help="delete an existing run dir of the same name")
    p.add_argument("--dry-run", action="store_true", help="print the lerobot-train command and exit")
    return p.parse_args()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:  # git missing or not a repo: still launch, just record unknown
        return "unknown"


def main() -> int:
    a = parse_args()

    if a.resume and a.init_checkpoint is not None:
        sys.exit("[train_dp] --resume and --init-checkpoint cannot be used together")

    init_checkpoint = None
    if a.init_checkpoint is not None:
        init_checkpoint = a.init_checkpoint.expanduser().resolve()
        weights = init_checkpoint / "model.safetensors"
        if not weights.exists():
            sys.exit(f"[train_dp] pretrained weights missing: {weights}")

    dataset_root = a.dataset_root.expanduser().resolve()
    info = dataset_root / "meta" / "info.json"
    if not info.exists():
        sys.exit(f"[train_dp] not a LeRobotDataset: {info} missing")
    features = json.loads(info.read_text())["features"]
    missing = [k for k in ("observation.state", "action") if k not in features]
    if missing:
        sys.exit(f"[train_dp] dataset lacks required feature(s) {missing}")
    has_env = "observation.environment_state" in features
    has_img = any(k.startswith("observation.image") for k in features)
    if not (has_env or has_img):
        sys.exit("[train_dp] DiffusionPolicy needs observation.environment_state or an image feature "
                 "in addition to observation.state - re-convert the dataset with the state split")

    repo_id = a.repo_id or f"local/{dataset_root.name}"
    run_dir = (a.runs_dir / a.run_name).resolve()
    if run_dir.exists() and not a.resume:
        if a.overwrite:
            shutil.rmtree(run_dir)
        else:
            sys.exit(f"[train_dp] run dir exists: {run_dir}  (use --resume, --overwrite, or a new --run-name)")

    # Frames whose action window would run past the episode end are dropped from
    # sampling; LeRobot's own default (7) is only right for horizon 16 / 8 / 2.
    drop_n_last = a.horizon - a.n_action_steps - a.n_obs_steps + 1

    lerobot_dir = run_dir / "lerobot"
    train_bin = Path(sys.executable).with_name("lerobot-train")
    if not train_bin.exists():
        sys.exit(f"[train_dp] {train_bin} not found - run this script with the LeRobot venv's python")

    policy_args = ["--policy.type", "diffusion"]
    if init_checkpoint is not None:
        policy_args = ["--policy.path", str(init_checkpoint)]

    cmd = [
        str(train_bin),
        "--dataset.repo_id", repo_id,
        "--dataset.root", str(dataset_root),
        *policy_args,
        "--policy.device", "cuda",
        "--policy.push_to_hub", "false",
        "--policy.horizon", str(a.horizon),
        "--policy.n_action_steps", str(a.n_action_steps),
        "--policy.n_obs_steps", str(a.n_obs_steps),
        "--policy.drop_n_last_frames", str(drop_n_last),
        "--policy.optimizer_lr", str(a.lr),
        "--output_dir", str(lerobot_dir),
        "--job_name", a.run_name,
        "--steps", str(a.steps),
        "--batch_size", str(a.batch_size),
        "--seed", str(a.seed),
        "--save_freq", str(a.save_freq),
        "--log_freq", str(a.log_freq),
        "--num_workers", str(a.num_workers),
        "--env_eval_freq", "0",
        "--eval_steps", "0",
        "--wandb.enable", "false",
    ]
    if a.resume:
        cmd += ["--resume", "true", "--config_path",
                str(lerobot_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json")]

    print("[train_dp] " + " ".join(cmd))
    if a.dry_run:
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    event_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    launch = {
        "started_utc": event_time,
        "git_commit": git_commit(),
        "dataset_root": str(dataset_root),
        "dataset_features": {k: v.get("shape") for k, v in features.items()},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "drop_n_last_frames": drop_n_last,
        "command": cmd,
    }
    launch_path = run_dir / "launch.json"
    if a.resume:
        if not launch_path.exists():
            sys.exit(f"[train_dp] cannot resume without original provenance: {launch_path}")
        resume_event = {
            "resumed_utc": event_time,
            "git_commit": launch["git_commit"],
            "command": cmd,
        }
        with (run_dir / "resume_history.jsonl").open("a") as history:
            history.write(json.dumps(resume_event) + "\n")
    else:
        launch_path.write_text(json.dumps(launch, indent=2))
    with (run_dir / "train.log").open("a") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        rc = proc.wait()
    print(f"[train_dp] lerobot-train exited {rc}; run dir: {run_dir}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
