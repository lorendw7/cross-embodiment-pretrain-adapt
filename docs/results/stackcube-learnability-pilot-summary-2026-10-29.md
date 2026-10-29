# StackCube learnability pilot result — 2026-10-29

The accepted single-seed Panda pilot completed normally. Training seed 1000
ran for 20,000 updates in 39 minutes 14 seconds and saved the frozen final
checkpoint. The final logged training loss was 0.003. Loss is a demonstration
fit diagnostic, not a task-success result.

## Frozen held-out evaluation

Evaluation used Panda seeds 20000--20049, torch seed 0, and 200 control steps.
The independent verifier re-derived every milestone and success flag from the
saved traces and found no integrity failures.

| Metric | Episodes |
| --- | ---: |
| Ever grasped | 19 / 50 |
| Ever lifted by 0.02 m | 4 / 50 |
| Ever horizontally aligned | 0 / 50 |
| Ever geometrically placed | 0 / 50 |
| Ever official success | 0 / 50 |
| Final-step official success | 0 / 50 |
| Five-step stable release | 0 / 50 |

The frozen continuation gate required at least 10/50 final-step successes. The
observed 0/50 fails that gate. The formal four-condition matrix was not launched.

## Training-scene diagnostic

The predeclared failure diagnostic evaluated the same checkpoint on training
scene seeds 0--19. These rows are diagnostic only and are never pooled with the
held-out score. Their independent verification also passed.

| Metric | Episodes |
| --- | ---: |
| Ever grasped/lifted/aligned/placed | 20 / 20 for each milestone |
| Ever official success | 20 / 20 |
| Five-step stable release | 20 / 20 |
| Final-step official success | 1 / 20 |

The policy can reproduce the demonstrated multi-stage sequence on its training
layouts, but it does not generalize to new layouts. It also continues acting
after a stable success and usually destroys the final stack before step 200.
The first held-out failure boundary is earlier: some episodes grasp or lift,
but none reaches alignment. This supports a capability/generalization stop,
not a converter, evaluator, or milestone-accounting failure.

Artifacts:

- `stackcube_learnability_s1000_training_provenance.json`: checkpoint, launch,
  completion and artifact-hash audit;
- `stackcube_learnability_s1000.json`: frozen held-out rows and traces;
- `stackcube_learnability_s1000.verification.json`: independent held-out audit;
- `stackcube_learnability_s1000_train_scenes.json`: open-book diagnostic;
- `stackcube_learnability_s1000_train_scenes.verification.json`: independent
  diagnostic audit.

A revised capability pilot requires a written amendment before new training.
The cleanest one-variable repair is to increase the Panda demonstration count
while preserving model, optimizer, checkpoint and evaluation contracts. A
separate post-success hold-tail intervention would answer the final-state drift
question, but combining both changes in one run would confound diagnosis.
