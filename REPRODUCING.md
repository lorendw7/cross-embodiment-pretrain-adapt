# Reproduction guide

## 1. Verify and regenerate numerical results

Run from the root of a fresh download with Python 3.10 or later:

```sh
python reproduce.py
```

Only the Python standard library is needed. All manifest-listed files are
checked before aggregation. Four independent aggregators validate per-episode
records and regenerate the summaries and contrasts. The resulting bytes
must match the release manifest. Run this check before editing any files or
regenerating figures; changed files intentionally fail integrity verification.
An integrity failure should be investigated or compared with a fresh download.

## 2. Regenerate figures

Use a separate working copy after numerical verification:

```sh
python -m pip install -r requirements-figures.txt
python scripts/plot_pickcube_variability.py
python scripts/plot_pushcube_pretrain_adapt.py
python scripts/plot_review_controls.py
python scripts/plot_pushcube_random_subset_variability.py
```

Outputs are written to `docs/figures/`. Plotting requires NumPy and Matplotlib.
The requirements describe compatible versions, not a complete training lockfile.
Rendered image bytes can vary with plotting versions and platform fonts;
the evaluation records and numerical summaries define the reported results.

## 3. Inspect the training protocol

Each source method selects 50 XArm6 demonstrations, pretrains for 20,000
updates and adapts on the fixed Panda-50 set for 5,000 updates. Scratch
uses only the second stage. Panda-only uses the same Panda-50 set for
both stages. Training seeds are 1000, 1001 and 1002. Adaptation transfers
policy weights and starts a new optimizer/scheduler with Panda statistics.

Primary evaluation seeds are 10000--10049; PickCube confirmation uses
20000--20049. Horizons are 100 environment steps for PickCube and 200 for
PushCube. A rollout succeeds if the task success flag is true at least once.

| Source | Role |
|---|---|
| `scripts/action_space.py` | Shared gripper convention and quaternion sign |
| `scripts/convert_to_lerobot.py` | Task-state/action conversion and provenance |
| `scripts/mix_datasets.py` | Materialize dataset subsets and mixtures |
| `scripts/score_dtw.py`, `scripts/select_*.py` | Geometric scores and fixed subset construction |
| `scripts/gen_demos.py`, `scripts/replay_state.py` | Motion-planning generation and controller replay |
| `scripts/train_dp.py` | Policy initialization, fresh adaptation and training launch |
| `scripts/eval_dp.py` | Closed-loop policy evaluation |

`configs/runs/` contains 90 stage configurations for 48 adaptation and 42
pretraining runs. Each `launch.json` identifies the dataset, training command
and parent checkpoint. Resolved configurations record architecture,
normalization and optimization settings. Small preprocessing tensors are
included. These directories contain configuration records, not policy weights.

`configs/datasets/` contains 18 metadata directories. Episode indices and
simulator reset seeds are separate identifiers; use the conversion/subset
manifests and `mix.json` files to map between them. Fixed source-selection
lists and the PushCube split are under `docs/results/`.

## 4. Requirements for full retraining

The original runs used Ubuntu 22.04 under WSL, Python 3.12, LeRobot 0.6.1,
ManiSkill 3.0.1 and CUDA-enabled PyTorch on an RTX 5070 Ti laptop. Motion
planning used a separate Python 3.11 environment with NumPy below 2.
Replay/evaluation wrappers use CPU rendering with lavapipe. These are
recorded environment facts; a clean training installation has not been tested
from this release.

Full retraining requires obtaining or regenerating the successful raw
demonstrations, replaying them with end-effector delta-pose control, converting
them, reconstructing the frozen subsets and remapping configuration paths.
Use the retained data manifests to verify scene IDs and counts. Newly generated
trajectories require separate validation before being treated as the same data.
The raw trajectories and trained policies are absent, so the numerical
quickstart does not re-execute simulation or training.

Sanitized logical roots are `/workspace` for runs/datasets,
`/workspace/demos` for raw demonstrations, and `/workspace/code` for code.
Local dataset namespaces use `local/`. Some reference scripts contain these
absolute paths and need adjustment on a new machine. The converter's existing
`OVERWRITE=True` setting replaces a dataset at its configured destination;
use a new output directory when reconstructing data.

Launch Git hashes and timestamps were removed for anonymous review. Outcome
rows, scene/training seeds and numerical configurations were retained.
Contrast input hashes correspond to the sanitized evaluation files.

## 5. Post-review controls

This release includes two controls added after the original anonymous release:

1. PickCube pretraining on 50 new Panda demonstrations, disjoint from the
   target Panda-50 set and generated from the exact simulator scene seeds of
   the primary Random-XArm6 source subset. The training schedule remains
   20,000 source updates followed by 5,000 target updates.
2. PushCube Panda-only training for 25,000 uninterrupted updates, plus a branch
   from each 20,000-update checkpoint with a fresh optimizer for another 5,000
   updates. Intermediate checkpoints use 20 fixed diagnostic scenes; final
   endpoints use the same 50-scene protocol as the paper.

Run these checks from the release root with Python 3.10 or later:

```sh
python scripts/analyze_review_controls.py
python scripts/verify_review_control_results.py
python scripts/plot_review_controls.py
```

The verifier independently checks all 36 raw evaluation files and their hashes.
Sanitized launch and checkpoint configurations remain under
`configs/review_controls/`; policy weights, trajectories and local cleanup
records are not distributed.

## 6. Clean PushCube replication and StackCube gates

The clean PushCube regenerated-pool replication can be recomputed with the
standard library:

```sh
python scripts/analyze_pushcube_random_subsets.py
python scripts/verify_pushcube_random_subset_results.py
```

The quickstart independently recounts the two StackCube capability files using
only the standard library. Full milestone geometry verification requires NumPy:

```sh
python -m pip install numpy
python scripts/verify_stackcube_eval_results.py docs/results/stackcube_learnability_s1000.json --expected-seed0 20000
python scripts/verify_stackcube_eval_results.py docs/results/stackcube_repair050_s1000.json --expected-seed0 30000
```

The saved training-provenance reports contain checkpoint/configuration hashes,
but the approximately 999 MB model files are not distributed. StackCube is a
stopped Panda capability check, not a completed cross-embodiment experiment.
