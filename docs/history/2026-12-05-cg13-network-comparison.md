# cg13: fixed-window capacity, architecture and normalization experiments

## Status and scope

Artifacts: `scratch/20261205-080923-cg13-network-comparison/`.
Started 2026-12-05; this report was written 2026-12-06 while the independent-seed
green repeat was still running. At the reporting snapshot it had completed
validation through epoch 28. Its approved target is now **90 epochs**, not a
completed result. The original capacity runs, first green run, two architecture
ablations and normalization diagnostics described below are complete.

This was isolated offline training/evaluation on existing cg13 data. No self-play,
playing-strength evaluation, promotion, ratings change or publication was performed.
A possible cg14 continuation was discussed, but not launched by this experiment.

## Questions

1. Does a larger trunk learn/generalize better from cg13's current replay data?
2. Does the small 4×32 eventually catch up if trained longer?
3. Does the new architecture package improve on the original 8×64?
4. Are apparent value/score regressions related to BatchNorm statistics,
   architecture interactions, or training randomness?

This follows the [fixed-window extra-training test](2026-12-03-cg13-fixed-window-extra-training.md)
and [fixed-set checkpoint evaluation](2026-12-03-cg13-fixed-set-evaluation.md).
Unlike the earlier extra-training test, the initial models here were trained
**from scratch**, not continued from cg13-r0060.

## Frozen data and training recipe

The window was reselected at cg13 round 60 using the updated retention rules,
not copied from the campaign's previously frozen round-60 selection:

- Lineage generated-position count `d = 2,069,478`.
- KataGo combined-position window target: **703,919 positions**.
- Retention budgets proportional to board side length × configured size weight,
  capped by availability with redistribution; newest whole eligible games per size,
  canonical duplicates counted once. Whole games overshoot to **704,274 positions**.
- Candidates: cg13 rounds 1–60 plus explicit bootstrap games.
- Select the combined window before splitting; preserve permanent game-level
  holdout assignments. No held-out game was reassigned to training.

| Split | Games | Eligible positions |
|---|---:|---:|
| Train | 5,207 | 690,319 |
| Validation | 104 | 13,955 |
| Total | 5,311 | 704,274 |

| Board | Training positions | Validation positions |
|---|---:|---:|
| 9×9 | 74,135 | 1,295 |
| 11×11 | 90,391 | 1,796 |
| 13×13 | 106,861 | 2,218 |
| 15×15 | 123,084 | 2,692 |
| 17×17 | 139,830 | 2,654 |
| 19×19 | 156,018 | 3,300 |

Corpus fingerprint:
`847e4574189255bd0ffd62559ed8f862ba4f0a622bfe7aada792f2cd43fb0755`.

Each sampled epoch uses **65,536 positions**, without replacement within the
epoch, with an availability-capped equal-position six-board training mixture.
Validation uses all held-out positions, not an equal-board downsample. Retention
weights and training-sample weights are different mechanisms.

Other settings matched cg13: batch 64, size-9 microbatch 64, six feature workers,
four Torch threads, density 4, FP32 CUDA, SGD LR 0.01/momentum 0.9/weight decay
1e-4, gradient clipping 5, D4 training augmentation, score/ownership loss weights
0.5 each. No validation augmentation. Original seed **20261205**. Continuations
preserve optimizer and RNG state; no LR schedule change or optimizer reset.

These are sampled epochs, **not exhaustive passes**:
20 epochs = 1,310,720 exposures; 40 = 2,621,440; 60 = 3,932,160;
90 = 5,898,240. One epoch matches the training exposure budget of one cg13
iteration, but does not include generation, a changing window or improving targets.

Roughly a quarter of sampled positions enable policy training, corresponding to
the campaign's expensive-search moves. Value, score and ownership train on all
eligible positions. Policy loss normalizes over policy-enabled rows, not all rows.

### Isolation and timing

Runs were sequential on an NVIDIA GeForce GTX 1080; the GPU was idle at launch.
Selected SGFs were copied into scratch. Existing feature-cache sidecars were
linked for read-only access; missing caches were prepared in scratch before
training, then training required caches. Decoding, augmentation, collation and
transfers remain in phase timings.

`runtime/` freezes the original trainer; `runtime-next/` freezes main-code commit
`0bfb27cd80b272d0a72951c03bdb58792871ab2a`. `runtime-ablation/` copies the latter,
adding only CLI forwarding for existing architecture switches. Code/config,
checkpoint, feature-binary and corpus hashes are retained in the plans.

## 1. Trunk capacity screen

All four started fresh, with identical head widths and training recipe:

| Network | Parameters | Initial epochs | Current completed epochs |
|---|---:|---:|---:|
| 4×32 | 88,391 | 20 | 60 |
| 8×64, original/yellow | 629,543 | 20 | 60 |
| 16×64 | 1,255,303 | 20 | 20 |
| 8×96 | 1,385,703 | 20 | 20 |

Initial held-out means over **epochs 16–20**, lower is better:

| Network | Policy CE | Value MSE | Score MSE | Median train time relative to 8×64 |
|---|---:|---:|---:|---:|
| 4×32 | 5.83946 | 0.69877 | 0.035816 | 0.72× |
| 8×64 | 5.66707 | 0.66154 | 0.033556 | 1.00× |
| 16×64 | 5.67441 | 0.66843 | 0.034724 | 1.60× |
| 8×96 | 5.65667 | 0.66228 | 0.033193 | 1.52× |

Median training phases were approximately 233, 325, 520 and 494 seconds,
respectively; validation approximately 26, 28, 36 and 33 seconds. Steady-state
medians exclude the first epoch. End-to-end child-run times, including startup,
scanning, saving and plotting, are separately recorded in `run-times.jsonl`.
These are **training timings, not inference/self-play performance measurements**.
Inference benchmarks were deferred by user agreement.

**Reading:** 4×32 trailed clearly. Larger trunks gave little held-out return
relative to 8×64 at this exposure budget. This does not establish convergence,
a capacity ceiling, or playing strength. Head widths were held fixed, so the
screen did not test head capacity.

## 2. Longer small/baseline training

4×32 and 8×64 were continued first to 40, then to 60 epochs. The smaller model
kept improving policy, but did not close the gap. Its validation score largely
stalled, and value remained noisy. Both models' training losses could improve
without equivalent validation improvements.

Means over **epochs 51–60**:

| Network / split | Policy CE | Value MSE | Score MSE |
|---|---:|---:|---:|
| 4×32 train | 5.67560 | 0.64408 | 0.029729 |
| 4×32 validation | 5.73861 | 0.70047 | 0.035744 |
| 8×64 train | 5.48838 | 0.60556 | 0.028507 |
| 8×64 validation | 5.52462 | 0.65458 | 0.033616 |

The persistent policy gap argues against assuming 4×32 will simply catch up with
more epochs. 8×64 remains an economical reference, not a proven optimal size.

## 3. Combined new architecture: green

`b8c64-next` bundled four changes, rather than isolating wider heads:

| Config | Original/yellow | Next/green |
|---|---|---|
| `residual_activation` | `post` | `pre` |
| `global_conditioning` | `head` | `residual` |
| `coarse_activation` | `linear` | `relu` |
| `value_channels` / `value_hidden` | 16 / 32 | 32 / 64 |

Policy hidden width stayed 16. The evaluation branch's pooled width grows from
48 to 96. Green has **635,335 parameters**, +5,792 (+0.92%) over yellow.
Scalar conditioning moved from once after the trunk to inside residual blocks;
it was **not** injected at both locations. Pre-activation moved BatchNorm/ReLU
relative to convolutions and the trunk endpoints; normalization remained BatchNorm.

Green trained fresh for 40, then continued to 60. Means over **epochs 51–60**:

| Model / split | Policy CE | Value MSE | Score MSE |
|---|---:|---:|---:|
| Yellow train | 5.48838 | 0.60556 | 0.028507 |
| Green train | 5.46882 | 0.60294 | 0.028562 |
| Yellow validation | 5.52462 | 0.65458 | 0.033616 |
| Green validation | 5.52846 | 0.66984 | 0.036112 |

Green had a small training-fit advantage, but worse average validation value and
score in this run. Policy was effectively tied. This was initially interpreted
more confidently than warranted: **individual checkpoint ordering reverses**.
For example, value validation at epoch 57 was yellow 0.68849 versus green
0.64789; at epoch 60 it was yellow 0.61860 versus green 0.67796.

Thus epoch 60 particularly favored yellow. Interval means are more informative
than final dots, but adjacent epochs are correlated—not independent replicates.

### Comparison with original cg13

For orientation only, the original campaign's round-60 losses versus scratch
8×64 means over epochs 36–40 were:

| Model / split | Policy CE | Value MSE | Score MSE |
|---|---:|---:|---:|
| cg13-r0060 train | 5.38162 | 0.59375 | 0.031125 |
| Scratch 8×64 train | 5.51302 | 0.61250 | 0.028975 |
| cg13-r0060 validation | 5.42374 | 0.65513 | 0.040292 |
| Scratch 8×64 validation | 5.56714 | 0.64245 | 0.033282 |

These use different selected corpora/holdouts and training histories. The original
campaign inherited earlier learning and used a sliding window. Do not treat this
as a controlled ranking. Recovering much supervised performance from the recent
window is not itself surprising or evidence of equivalent playing strength.

## 4. Epoch-60 evaluation-mode probes

Online training metrics use training-mode predictions while weights change;
validation uses fixed weights and stored BatchNorm statistics. To make the
comparison cleaner, `eval_probe.py` selected **13,955 fixed training positions**,
without replacement, matching the full holdout's position counts exactly within
board-size × temporal-third × policy-enabled strata. Training and validation
games were disjoint. Temporal thirds are proxies, not tactical phases.

All three epoch-60 checkpoints evaluated those same training positions and the
full 13,955-position holdout, with no augmentation, gradients or updates, using
each candidate's frozen runtime. Model tensors and checkpoint hashes were checked
unchanged.

| Model / split | Policy CE | Value MSE | Score MSE |
|---|---:|---:|---:|
| 4×32 train probe | 5.61198 | 0.66050 | 0.030237 |
| 4×32 validation | 5.64759 | 0.65732 | 0.033240 |
| Yellow train probe | 5.45140 | 0.60593 | 0.028361 |
| Yellow validation | 5.48986 | 0.61860 | 0.031568 |
| Green train probe | 5.44099 | 0.66124 | 0.032360 |
| Green validation | 5.48353 | 0.67796 | 0.036063 |

Green's value/score weakness appeared on training positions too, not only unseen
games. This motivated normalization diagnostics; it did not by itself prove a
train/eval-mode penalty, since online training metrics used other positions and
evolving weights. Artifacts: `eval-probe/`, `eval-probe.log`.

## 5. BatchNorm diagnostics, not retraining

### Current-batch statistics versus stored statistics

`bn_probe.py` evaluated identical positions in identical batches, overriding only
BatchNorm forward to compute current-batch statistics without reading/updating
stored running statistics. Parameters, buffers and checkpoint hashes remained
unchanged. All three models were tested.

| Model / split | Value MSE, stored | Value MSE, batch |
|---|---:|---:|
| Yellow train probe | 0.60593 | 0.59685 |
| Green train probe | 0.66124 | 0.59720 |
| Yellow validation | 0.61860 | 0.65860 |
| Green validation | 0.67796 | 0.63799 |

Green's training-value disadvantage disappeared with current-batch statistics.
Its validation value improved, while yellow's worsened. Green validation score
MSE did **not** improve: 0.036063 → 0.036211.

This demonstrates substantial normalization sensitivity in this checkpoint,
not that pre-activation generally fails. Current-batch predictions depend on
neighboring positions, and validation batches may contain correlated positions
from one game. These are diagnostic results, not deployable inference scores or
permission to calibrate on validation. Artifacts: `bn-probe/`, `bn-probe.log`.

### Training-only recalibration

`recalibrate_bn.py` reset the disposable green copy's running statistics and
accumulated cumulative moving averages (`momentum=None`) on **65,536 training
positions only**, equal-position available mixture, seed 20261208, no augmentation,
gradients or optimizer. Then both probes were evaluated normally using the new
fixed stored statistics. Calibration took about 156 seconds. Learned weights and
the original checkpoint were unchanged; only recalibrated buffers were saved in
scratch.

| Validation metric | Original green | Recalibrated green | Original yellow |
|---|---:|---:|---:|
| Policy CE | 5.48353 | 5.47049 | 5.48986 |
| Value MSE | 0.67796 | 0.66402 | 0.61860 |
| Score MSE | 0.036063 | 0.034648 | 0.031568 |

Recalibration helped but did not close the evaluation gap. Normalization
statistics contribute; a simple refresh is not a full remedy. This is one
checkpoint and calibration protocol, not an architecture-wide diagnosis.
Artifacts: `bn-recalibration/`, `bn-recalibration.log`.

## 6. Independent rollbacks from green

Two fresh 30-epoch runs changed **one field each** from green, not cumulative
rollbacks. Both retained wide heads and nonlinear coarse policy:

| Variant | Residual activation | Scalar conditioning | Plot color |
|---|---|---|---|
| Yellow control | Post | After trunk | Yellow |
| Green control | Pre | Inside blocks | Green |
| `b8c64-next-post` | **Post** | Inside blocks | Blue |
| `b8c64-next-head` | Pre | **After trunk** | Pink |

Controls were restricted to their first 30 epochs in the separate ablation plot.
Matched recipe/seed, sequential runs; no retraining of controls.

Held-out means over **epochs 21–30**:

| Variant | Policy CE | Value MSE | Score MSE |
|---|---:|---:|---:|
| Yellow | 5.61782 | 0.67382 | 0.034073 |
| Green | 5.62955 | 0.69770 | 0.035960 |
| Blue: post-activation | 5.61083 | 0.68164 | 0.033809 |
| Pink: scalars after trunk | 5.59772 | 0.65995 | 0.033958 |

Both rollbacks recovered much of green's held-out deficit with very similar
training losses. Pink retained pre-activation and performed well; blue retained
repeated scalar injection and performed reasonably. This does **not** isolate one
universally harmful change. A pre-activation/conditioning interaction and an
unlucky original green run both remain plausible. Neither ablation establishes
that wider heads or nonlinear policy individually improve anything.

## 7. Independent-seed green repeat: in progress

`b8c64-next-seed2` repeats green's exact architecture with seed **20261209**
(original 20261205), fresh weights/optimizer, same frozen corpus/holdout and other
settings. The changed seed affects **initialization, sample sequence and D4
augmentation**, not initialization alone. Plot color: **`#CF0`**.

Approved initially for 30, then extended to 60 and finally **90 total epochs**.
The first process finishes its 30 target; a lock-queued process reads the updated
target and resumes with optimizer/RNG preserved. Continuation files retain their
earlier names `green-repeat60.log` / `green-repeat60.pid` despite the 90 target.

Do not report a final repeat result yet. At this snapshot, a completed common
interval already illustrates seed sensitivity: validation value MSE averaged over
epochs 16–20 was **0.70540 for original green versus 0.65314 for the repeat**;
score MSE was similar, 0.036045 versus 0.035961. This weakens a confident attribution
of green's value deficit to architecture alone. It does not prove equivalence or
rule out an interaction. Finish the run and compare matched epoch intervals.

## Conclusions so far and limitations

- 4×32 trails 8×64, particularly in policy, even after longer matched exposure.
- Larger trunks showed little held-out return in the initial 20-epoch screen.
  They were not continued to 60; unequal-budget endpoints cannot rank capacity.
- Policy learning generalizes more consistently than value/score in these plots.
  Score has a persistent held-out gap; value is highly checkpoint-sensitive.
- Original green's average evaluation weakness is measurable, but its exact cause
  is unresolved. Both independent rollbacks help, and the repeat demonstrates
  substantial seed sensitivity. Earlier causal readings were too confident.
- BatchNorm sensitivity was demonstrated at epoch 60, but that checkpoint also
  particularly favored yellow. Those diagnostics should not be generalized to
  every epoch or seed.
- Validation has only 104 games across six sizes; positions are correlated. The
  set is fixed, so jumps reflect changed predictions, not resampled validation.
  Different train/validation mixtures and train/eval modes also complicate naive
  comparisons. Small networks are not inherently incapable of overfitting.
- One run per variant, two seeds for green (second unfinished), repeated use of
  the same holdout, and no playing matches: these are exploratory findings, not
  reliable architecture rankings or evidence for promotion.

## Artifact map

All paths below are under the scratch experiment directory:

- `plan.json`, `extension-plan.json`, `extension60-plan.json`: original corpus,
  recipe and continuation budgets; earliest plans retain their historical targets.
- `next-plan.json`, `ablation-plan.json`, `green-repeat-plan.json`: architecture
  configs, seeds, frozen-code hashes and current repeat target.
- `measurements.jsonl`, `ablation-measurements.jsonl`: per-phase losses/timings;
  latter contains both independent rollbacks and the repeat. A live training phase
  may precede its completed validation/checkpoint; do not treat it as a full epoch.
- `comparison.png` / `.svg`: main capacity/package dashboard, now including CF0
  through its full run. `timing-summary.csv`: associated phase-speed summaries.
- `ablation-comparison.png` / `.svg`: independent rollbacks plus both controls and
  CF0, **first 30 epochs only**. `ablation-summary.csv`: corresponding summaries.
- `epoch20-summary/`, `pre-next-summary/`, `pre-cf0-main-summary/`: preserved earlier
  diagrams/timing snapshots. The original main plot was initially preserved while
  ablations ran, then explicitly updated by user request to include CF0.
- Candidate directories: every saved epoch plus `latest.pt` / `best.pt` and logs.
  `best.pt` is a within-run loss diagnostic, not a promotion decision.
- `eval-probe/`, `bn-probe/`, `bn-recalibration/`: read-only diagnostics and plans.
- `run.py`, `run_ablations.py`, `plot.py`, `plot_ablations.py`, `eval_probe.py`,
  `bn_probe.py`, `recalibrate_bn.py`: launch, resume, plotting and diagnostic scripts.

No new source-model publication or production-default change follows from this
report. Wider-head and other main-code defaults were changed separately by
explicit user choice; subsequent default-size/Dirichlet changes do not retroactively
alter these frozen offline runs.
