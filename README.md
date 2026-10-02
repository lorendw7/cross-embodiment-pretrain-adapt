# Cross-Embodiment Pretraining and Demonstration Selection

Companion materials for **Task-Dependent Benefits of Cross-Embodiment
Pretraining: A Controlled Study of Geometric Demonstration Selection**.

We study XArm6-to-Panda transfer on ManiSkill PickCube and PushCube with
state-based Diffusion Policy. Each source method selects 50 demonstrations,
pretrains for 20,000 updates, and adapts on the same 50 Panda demonstrations
for 5,000 updates. Seven conditions are evaluated across three training seeds.

## Main observations

- On PickCube, Random source pretraining achieves 76.0% mean success,
  compared with 6.7% for Scratch and 33.3% for Panda-only. The ordering
  persists on a second set of scenes from the same distribution.
- On PushCube, Scratch achieves 76.7%, Random 70.0%, and Panda-only 67.3%.
- The tested geometric selectors show no consistent advantage over Random.
  Additional Random subsets and the paired shortlist comparison expose
  variation in selector rankings.

See [all results and their interpretation](RESULTS.md).

![PickCube results across training seeds](docs/figures/pickcube_main_results.png)

## Reproduce the numbers

Download the files, open a terminal in the repository root, and run:

```sh
python reproduce.py
```

Python 3.10+ is sufficient. This command needs no GPU, downloads or extra
packages. It checks file hashes and independently regenerates the reported
summaries and paired contrasts from the retained episode outcomes.

Expected final line:

```text
PASS: all packaged hashes match; 69 evaluations and contrasts from 63 primary evaluations reproduced.
```

The package contains 3,450 episode records, representing 48 adaptation
checkpoints. The second PickCube evaluation reuses the primary checkpoints.
[Reproduction instructions](REPRODUCING.md) explain the environment, figures,
training sources and data requirements.

## Repository map

| Path | Contents |
|---|---|
| `reproduce.py` | Integrity check and numerical reproduction entry point |
| `RESULTS.md` | Results, comparisons and links to machine-readable evidence |
| `REPRODUCING.md` | Figure commands, protocol and retraining requirements |
| `docs/results/evals/` | Per-episode outcomes and evaluation settings |
| `docs/results/` | Summaries, contrasts, fixed subset and split lists |
| `docs/figures/` | Main result figures and Random-subset comparison |
| `configs/runs/` | 90 retained training-stage configurations and preprocessing statistics |
| `configs/datasets/` | 18 dataset metadata directories and selection provenance |
| `scripts/` | Aggregation, plotting, selection, conversion, training and evaluation sources |
| `MANIFEST.json` | SHA-256 hashes and evidence inventory |

## Reproduction scope

The release supports numerical reproduction from recorded evaluations and
inspection of the implemented protocol. Training sources and configurations
are included. Full retraining requires raw demonstrations and simulator
dependencies; the original trajectories and trained policy weights are not
distributed. The full training pipeline has not been rerun from this release.

Repository code is distributed under the [MIT license](LICENSE), with author
identity withheld for review. External dependencies retain their own licenses.
