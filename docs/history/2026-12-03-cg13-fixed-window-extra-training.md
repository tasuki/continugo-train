# cg13: twenty extra epochs on a fixed replay window

## Test

Could cg13's strength/loss plateau reflect insufficient training on good self-play
data? Continued cg13-r0060 in
`scratch/20261203-123304-cg13-fixed-window-extra20/`, using the campaign's frozen
training implementation. Preserved optimiser and RNG state, LR 0.01, architecture,
sampling weights and augmentation. Froze the exact corpus and validation split:
4,702 training games (690,328 eligible positions), 94 validation games (13,854
positions). The trainer verified the original corpus fingerprint.

Each epoch sampled 65,536 training positions across six board sizes. Twenty
additional epochs therefore gave 1,310,720 exposures, approximately 1.9 training
window equivalents—not twenty full passes. Saved every epoch: `train/epoch-0001.pt`
is the copied baseline; epochs 2–21 are the continuation. Results and plot are in
`train/training.log` and `train/metrics.png`.

## Results

Means over the first and last five **additional** epochs:

| Metric | First five | Last five |
|---|---:|---:|
| Train policy CE | 5.4028 | 5.3881 |
| Validation policy CE | 5.4119 | 5.4135 |
| Train value MSE | 0.5948 | 0.5912 |
| Validation value MSE | 0.6181 | 0.6262 |
| Train score MSE | 0.03064 | 0.03022 |
| Validation score MSE | 0.04074 | 0.04033 |
| Validation ownership MSE | 0.4344 | 0.4324 |

Small training gains, but no convincing broad validation improvement or clear
progressive overfitting pattern. This weakens insufficient training exposure as
the main explanation for the plateau under the current recipe. It does **not**
establish a capacity ceiling or distinguish capacity, competing objectives and
optimisation limitations. Aggregate losses still hide board-size/game-stage effects.

No playing-strength evaluation or promotion was performed; the original campaign
and published models were untouched. Do not increase the normal training budget
on this evidence alone. Next diagnostics: fixed-set losses by board size/game
stage, followed by a controlled larger-network comparison if warranted.
