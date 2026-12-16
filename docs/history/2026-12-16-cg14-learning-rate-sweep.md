# cg14 continuation: learning-rate sweep

## Decision

Change the training default SGD learning rate from **0.01 to 0.0003**.
The frozen-window continuation favors a broad **0.0001–0.001** range; 0.0003
achieved the best total held-out loss, but is not a uniquely established optimum.
This is evidence about continuing an already-trained model, not choosing an
initial LR for a fresh network or proving improved playing strength.

Changed `Options.lr` in `python/continugo_train/train.py` and the documented
constant. Continuations still inherit their parent checkpoint's saved options:
continuing the `20261122` campaign requires an explicit **`--lr 0.0003`** to
replace its previous LR. No campaign was launched or model promoted by this change.
The nine default/option-inheritance tests passed.

## Experiment

Artifacts, frozen plan, measurements and self-updating local dashboard:
`scratch/20261216-104211-baseline-lr-sweep/`.

All arms started from an independent copy of
`scratch/20261215-223711-current-score-warmstart/baseline/epoch-0020.pt`.
That is the **unchanged baseline after 20 additional sampled epochs** from the
original cg14 r0060 artifact in `artifacts/20261122`, not the original artifact
itself, and not the current-score-input treatment.

The initial request intended to reuse those existing 20 baseline epochs as the
control and train alternative LRs from the original start. It was instead
implemented as a continuation from the finished baseline. This was clarified,
and the user elected to retain this continuation experiment. Its results must
therefore be interpreted at that later training stage.

- Identical starting weights, BatchNorm buffers, SGD momentum and RNG states.
  Changed LR in both saved Options and optimizer parameter groups.
- Original baseline architecture and targets; no current-score input/projection.
- Exact frozen cg14 r60 window: **6,114 train games / 837,158 eligible positions**;
  **124 held-out games / 16,992 eligible positions**. No new self-play.
- **65,536 sampled training positions per epoch**, batch 64, inherited board-size
  sampling and D4 augmentation. Validation evaluated 10,818 positions per epoch.
- Momentum 0.9, weight decay 0.0001, grad clip 5, CUDA FP32, unchanged losses.
  Constant LR within each arm; no scheduler or momentum reset.
- Same per-epoch sample-sequence hashes and board-size counts checked across
  arms, using historical same-epoch checkpoints during catch-up.
- 0.03 was stopped after epoch 3. Other arms finished **11 additional epochs**:
  **720,896 training exposures per arm**, not eleven full corpus passes.
  Smaller LRs were added sequentially and caught up from the same common source;
  completed epochs of other arms were not recomputed.

## Matched epoch-11 results

Lower is better for all columns. These are held-out, eval-mode measurements.

| Constant LR | Total loss | Policy CE | Outcome MSE | Score MSE | Score MAE (points) | Ownership MSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0001 | 5.767319 | 5.719980 | **0.603770** | **0.035655** | 25.007 | 0.407583 |
| 0.0003 | **5.758539** | 5.707071 | 0.608699 | 0.035847 | 25.040 | 0.406392 |
| 0.001 | 5.767854 | **5.700570** | 0.613527 | 0.036002 | **24.931** | **0.405673** |
| 0.003 | 5.840103 | 5.721456 | 0.638187 | 0.036741 | 25.352 | 0.408537 |
| 0.01 | 5.960159 | 5.834449 | 0.632945 | 0.036532 | 26.285 | 0.415697 |

0.03 has no matched epoch-11 result. At epoch 3 its held-out total loss was
**7.110180**, with score MAE **43.502 points**, versus common starting values
**6.122558** and **26.779 points**. Its existing checkpoints/curve were retained.

## Learning speed and diminishing returns

| LR | Epoch-1 held-out loss | Best held-out loss | Best additional epoch |
|---:|---:|---:|---:|
| 0.0001 | 5.81819 | 5.76732 | 11 |
| 0.0003 | 5.79748 | **5.75027** | 8 |
| 0.001 | **5.78865** | 5.75307 | 5 |
| 0.003 | 5.85046 | 5.80967 | 4 |
| 0.01 | 6.03394 | 5.96016 | 11 |

Even 0.0001 improved quickly and was still improving at the endpoint. It was
not visibly stuck. One sampled epoch contains roughly 1,000 optimizer steps;
these plots do not resolve learning speed over the first few updates.

0.0003 and 0.001 gave similar results and traded wins across heads. Their best
total held-out losses occurred before epoch 11, while training losses continued
to fall: diminishing returns and possible mild overfitting, not a demonstration
that the last checkpoint is always best. 0.0001 may benefit from a longer budget;
that was not tested. Selecting the best observed checkpoint on this historically
monitored holdout is not an independent evaluation.

## Interpretation and limitations

- **0.01 was too aggressive for this fixed-window continuation.** Larger updates
  did not yield faster useful improvement; 0.003 was also worse overall than
  the smaller-LR range.
- **0.0003 is a reasonable next-continuation default**, based on best total loss,
  not because every metric preferred it. The small differences among
  0.0001/0.0003/0.001 do not establish a precise optimum or statistical significance.
- **BatchNorm is an unresolved mechanism behind the rapid initial improvement.**
  Training updates running means/variances independently of LR; validation uses
  those buffers. Some common early gain could be recalibration rather than weight
  learning. All arms used the same procedure, but this complicates interpreting
  the early drop. An LR-zero, training-mode statistics-refresh control was proposed
  but **not run**.
- This was one matched seed on frozen historical self-play data, not a fresh-data
  adaptation test, search evaluation or playing-strength match. A hypothetical
  advantage of higher LR for tracking new self-play targets was not measured.
  Monitor the chosen LR on the actual next continuation rather than assuming this
  sweep establishes its behavior under changing data.
