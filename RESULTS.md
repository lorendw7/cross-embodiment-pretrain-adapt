# Results and evidence

Success rates are percentages, averaged over training seeds 1000, 1001 and
1002. Parentheses give the observed minimum--maximum across those three runs.
Each run uses 50 evaluation scenes. These ranges describe seed variation.

| Condition | PickCube original | PickCube confirmation | PushCube |
|---|---:|---:|---:|
| Scratch | 6.7 (4--10) | 14.0 (8--24) | 76.7 (70--84) |
| Panda-only | 33.3 (30--38) | 47.3 (42--52) | 67.3 (66--68) |
| Random | 76.0 (72--80) | 89.3 (88--92) | 70.0 (68--72) |
| Closest-DTW | 74.0 (72--76) | 83.3 (82--84) | 68.0 (66--72) |
| Coverage | 69.3 (66--72) | 78.0 (68--86) | 68.0 (66--70) |
| DTW shortlist + Random | 76.7 (68--84) | 73.3 (70--78) | 70.7 (68--72) |
| DTW shortlist + Coverage | 72.7 (64--80) | 78.0 (76--80) | 70.7 (68--74) |

## Evidence map

| Comparison | Machine-readable source | Aggregator |
|---|---|---|
| Original PickCube and additional Random subsets | [Summary](docs/results/pretrain_adapt_summary.json) | `scripts/analyze_pretrain_adapt.py` |
| PickCube confirmation scenes | [Summary](docs/results/pickcube_confirmation_summary.json) | `scripts/analyze_pickcube_confirmation.py` |
| PushCube | [Summary](docs/results/pushcube_pretrain_adapt_summary.json) | `scripts/analyze_pushcube_pretrain_adapt.py` |
| Within-seed method differences | [Contrasts](docs/results/transfer_contrasts.json) | `scripts/analyze_transfer_contrasts.py` |

## Post-review control experiments

This release contains 36 independently verified evaluation files for two
diagnostic controls. Their [aggregate report](docs/results/review_controls_summary.json)
and [independent hash and outcome audit](docs/results/review_controls_verification.json)
are included with the raw evaluations.

For PickCube, pretraining on 50 additional Panda demonstrations that are
disjoint from the Panda-50 adaptation set but scene-matched to the primary
Random-XArm6 subset gives:

| Evaluation | Seed 1000 | Seed 1001 | Seed 1002 | Mean |
|---|---:|---:|---:|---:|
| Original scenes | 70 | 66 | 72 | 69.3 |
| Confirmation scenes | 86 | 86 | 84 | 85.3 |

Random XArm6 gives 76.0% and 89.3% on the same evaluations. The disjoint
same-embodiment control closes most of the gap from the repeated-data
Panda-only baseline. The XArm6 margin is 6.7 and 4.0 percentage points on
average and has the same direction for all three paired seeds, but one source
subset and three seeds do not establish a general morphology benefit.

For PushCube, the 50-scene final means are:

| Target-only schedule | Mean success |
|---|---:|
| Uninterrupted Panda-only, 25,000 updates | 65.3 |
| Panda-only, reset optimizer at 20,000 then train 5,000 | 66.7 |
| Original Panda-only 20,000 + 5,000 control | 67.3 |
| Scratch, 5,000 updates | 76.7 |

The reset and uninterrupted endpoints are similar, so the optimizer reset is
not the main explanation for the PushCube shortfall. Random XArm6 pretraining
at 70.0% is above both comparable long Panda-only diagnostics but below short
Scratch. The evidence therefore does not support source-induced negative
transfer; it points to training duration and optimization dynamics.

## What the comparisons establish

Random improves the PickCube mean over both target-only references. The
additional Random subsets have means of 71.3% and 68.0% on the original
scenes, alongside 76.0% for the primary subset. Each remains above both
target-only references, while rankings against geometric selection vary.

![Random subset variability](docs/figures/pickcube_random_subset_variability.png)

On PushCube, Random is 6.7 percentage points below Scratch and 2.7 points
above the original Panda-only control. The post-review schedule diagnostics
show that optimizer reset is not the main cause and that Random is not worse
than comparable long Panda-only training. Training duration and non-monotonic
optimization remain important qualifications to the short-Scratch comparison.

![PushCube success rates](docs/figures/pushcube_pretrain_adapt.png)

The confirmation scenes come from the same distribution and evaluate the
same policies. They were added after the shortlist methods were designed
from the original PickCube results. The evaluation sets are reported
separately. The 63 primary evaluation records comprise 7 conditions x 3
training seeds x 3 task/evaluation settings. Six additional Random-subset
records bring the package total to 69; each contains 50 episode outcomes.

The independently trained policies are the training replicates. Shared
scenes, reused checkpoints and method comparisons retain their dependence;
the 3,450 recorded episodes are not 3,450 independent training runs.
