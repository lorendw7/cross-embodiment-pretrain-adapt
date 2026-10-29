# StackCube capability-repair pilot result — 2026-10-29

## Decision

The 50-demonstration Panda repair pilot failed its frozen continuation gate.
The formal four-condition StackCube matrix remains inactive and no further
StackCube training is admitted by this result.

This is a useful negative capability check, not evidence that
cross-embodiment pretraining fails. The pilot contains no XArm6 pretraining
condition and therefore cannot estimate an embodiment contrast.

## Frozen comparison

The repair changed only target-scene coverage relative to the original pilot:
successful Panda demonstrations at seeds 50--79 were added to seeds 0--19,
giving 50 demonstrations. The state-based Diffusion Policy, 20,000-update
budget, optimizer settings, checkpoint rule and 200-step rollout horizon were
unchanged. Evaluation used 50 fresh Panda scenes at seeds 30000--30049.

The independent training-provenance audit passed. It records the final
20,000-step checkpoint, final loss 0.005, finite gradient norm 0.172 and hashes
for the launch, log, model, configuration and normalization files. The
independent result audit also passed all integrity checks.

## Re-derived outcomes

Counts below are independently recomputed from the 50 episode rows in
`stackcube_repair050_s1000.json`; they are not copied from the evaluator's
top-level rates.

| Outcome reached at least once | Episodes |
| --- | ---: |
| Grasp | 38 / 50 |
| Lift | 12 / 50 |
| Alignment | 4 / 50 |
| Placement | 4 / 50 |
| Official success | 1 / 50 |
| Five-step stable release | 1 / 50 |
| Official success at final step | 0 / 50 |

The sole ever-success occurred at evaluation seed 30035. The frozen
continuation threshold was at least 10/50 final-step successes, so 0/50 is an
unambiguous stop.

## Interpretation boundary

Adding 30 successful training scenes improved early-stage behavior but did not
repair held-out StackCube success. The result narrows the likely failure from
"the policy never learned to approach or grasp" to a later-stage composition
problem: grasping is common, lifting is less common, and alignment/placement
rarely complete. Post-success drift remains visible, but one ever-success is
too little evidence to justify a hold-tail-only training campaign.

The experiment does **not** isolate model capacity. Only one architecture,
state representation, horizon and training budget were tested. The saved model
file is approximately 999 MB, so describing the failure as simply "the model
is too small" is not supported by the artifact size either. Capacity,
state-only representation, action horizon, demonstration diversity and the
behavior-cloning objective remain confounded hypotheses.

For the current paper, the defensible generalization claim stays narrow:
task-specific source pretraining can change limited-data adaptation on two
state-based cube tasks, while tested geometric selectors show no stable
advantage over Random. The present study does not establish broad
task/object/embodiment generalization and should not be described as a
generalist-policy study.

## Artifacts

- `docs/results/stackcube_repair050_s1000.json`: 50 episode rows and milestone
  traces.
- `docs/results/stackcube_repair050_s1000.verification.json`: independent
  integrity and gate decision.
- `docs/results/stackcube_repair050_s1000_training_provenance.json`: independent
  checkpoint and training-log provenance.
- `docs/stackcube-capability-repair-pilot.md`: frozen pre-outcome contract.

