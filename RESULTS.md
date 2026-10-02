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

## What the comparisons establish

Random improves the PickCube mean over both target-only references. The
additional Random subsets have means of 71.3% and 68.0% on the original
scenes, alongside 76.0% for the primary subset. Each remains above both
target-only references, while rankings against geometric selection vary.

![Random subset variability](docs/figures/pickcube_random_subset_variability.png)

On PushCube, Random is 6.7 percentage points below Scratch and 2.7 points
above Panda-only. Panda-only also finishes below Scratch. The available
controls establish an endpoint comparison and leave the roles of training
duration, stage transition and source embodiment unresolved.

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
