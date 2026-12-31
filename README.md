# Cross-Embodiment Pretraining and Demonstration Selection

Companion materials for our ICRCA 2027 paper, accepted under the title
**Geometric Demonstration Selection for Cross-Embodiment Pretraining: A
Controlled Study**. Earlier review versions of this study were titled
*Task-Dependent Benefits of Cross-Embodiment Pretraining: A Controlled Study
of Geometric Demonstration Selection*. Citation details will be added when the
proceedings are published.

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
- A post-review, scene-matched disjoint Panda control reaches 69.3% and 85.3%
  on the two PickCube evaluations, showing that additional scene coverage
  explains most of the Random-XArm6 gain. XArm6 retains mean margins of 6.7
  and 4.0 percentage points across the three paired seeds.
- On PushCube, uninterrupted Panda-only training for 25,000 updates reaches
  65.3%, while resetting the optimizer at 20,000 updates reaches 66.7%.
  These controls do not support source-induced negative transfer.
- A separate clean PushCube replication over three regenerated Random-50
  subsets has means of 68.0%, 64.7%, and 64.7%; it is not pooled with the
  original matrix.
- Two audited Panda StackCube capability pilots score 0/50 final-step success.
  The 50-demo repair reaches 1/50 ever-success; no XArm6 pretraining condition
  ran, so these are capability gates rather than transfer results.

See [all results and their interpretation](RESULTS.md).

![Main results across tasks and training seeds](docs/figures/main_task_results.png)

![Post-review diagnostic controls](docs/figures/review_controls.png)

## Reproduce the numbers

Download the files, open a terminal in the repository root, and run:

```sh
python reproduce.py
```

Python 3.10+ is sufficient. This command needs no GPU, downloads or extra
packages. It checks file hashes and independently regenerates the reported
summaries and paired contrasts from the retained episode outcomes.

Run it on Linux or WSL, where it was tested. On native Windows, Python writes
the regenerated text files with CRLF line endings, so the final byte comparison
fails; restore the files afterwards with `git checkout -- docs/results`.

Expected final line:

```text
PASS: all packaged hashes match; 78 main-study, 36 control, and 2 StackCube capability evaluations reproduced.
```

The package contains 5,080 episode records: 3,900 from the main study and
clean PushCube replication, 1,080 from the two controls, and 100 from the two
StackCube capability evaluations. The original main study represents 48 adaptation
checkpoints; the second PickCube evaluation reuses the primary checkpoints.
[Reproduction instructions](REPRODUCING.md) explain the environment, figures,
training sources and data requirements. The post-review controls are included
under `docs/results/review_controls_*`, together with 36 independently verified
evaluation files and their sanitized run configurations.

## Repository map

| Path | Contents |
|---|---|
| `reproduce.py` | Integrity check and numerical reproduction entry point |
| `RESULTS.md` | Results, comparisons and links to machine-readable evidence |
| `REPRODUCING.md` | Figure commands, protocol and retraining requirements |
| `docs/results/evals/` | Per-episode main-study, control and clean-replication outcomes |
| `docs/results/` | Summaries, contrasts, fixed subset and split lists, selected-set composition, the New Panda-50 episode manifest, Coverage stability and the failure-stage sample |
| `docs/figures/` | Main result figures and Random-subset comparison |
| `configs/runs/` | 90 retained main-study training-stage configurations and preprocessing statistics |
| `configs/review_controls/` | 12 sanitized control-run records and checkpoint configurations |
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
