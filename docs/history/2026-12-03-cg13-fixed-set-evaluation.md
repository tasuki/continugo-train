# cg13: fixed-set evaluation across checkpoints

## Method

Read-only comparison of cg12-r0060 and all twelve rated cg13 checkpoints on the
same 94 held-out games / 13,854 eligible positions from cg13-r0060's final replay
window. Used the campaign's frozen training implementation and feature binary,
with no augmentation. Verified SGF/checkpoint hashes, compatible features and no
selected game assigned to training in each checkpoint's manifest/split history.
The r0060 aggregate metrics reproduced its original validation results.

Reported policy CE, target entropy and KL, value MSE, score MSE/NLL and ownership
MSE overall, per board size, and per early/middle/late third of each completed
game. Thirds are temporal bins, not tactical phases. Policy metrics use only
policy-enabled positions; other metrics use all eligible positions. Value targets
retain the training objective's jigo-as-loss convention.

Artifacts: `scratch/20261203-213413-cg13-fixed-set-eval/` contains the frozen plan,
validation manifest, `metrics.csv`, `results.json`, script and progress log.
No training, self-play or promotion was performed.

## Findings

### Policy learning is real; value learning is uneven

All-board aggregates (lower is better):

| Checkpoint | Policy KL (nats) | Value MSE | Score MSE |
|---|---:|---:|---:|
| cg12-r0060 | 3.384 | 0.826 | 0.0504 |
| cg13-r0005 | 3.091 | 0.645 | 0.0428 |
| cg13-r0040 | 2.827 | **0.607** | 0.0399 |
| cg13-r0060 | **2.804** | 0.655 | 0.0403 |

Because positions and targets are identical, policy gains cannot be explained by
changing target entropy. Policy KL improves within every board size from cg12-r0060
to cg13-r0060. Later gains are smaller and non-monotonic.

r0040 has the lowest aggregate value error among evaluated checkpoints, with
r0045 and r0050 close behind. From r0040 to r0060, value error worsens on five of
six board sizes; 9×9 is the exception. This makes better position evaluation a
plausible contributor to r0040's strong 13×13 tournament result, not a proven
explanation: r0040 is not the best value predictor on the 13×13 subset itself
(r0020 has lower MSE there).

### The value plateau is not just unpredictable openings

All-board value MSE by temporal third:

| Stage | r0040 | r0060 |
|---|---:|---:|
| Early | 0.965 | 0.974 |
| Middle | **0.683** | 0.757 |
| Late | **0.168** | 0.230 |

Early outcome prediction remains difficult; a constant zero prediction would have
MSE 1 under these targets. Late-game prediction is substantially better, consistent
with qualitative observations that recent self-play games finish reasonably.
However, r0060's deterioration relative to r0040 extends into middle and late
positions, not only uncertain openings.

## Interpretation and limitations

The working diagnosis is **improving imitation of search policy, with less stable
value learning that does not reliably improve alongside it**. Together with the
[fixed-window extra-training test](2026-12-03-cg13-fixed-window-extra-training.md),
this argues against simply adding more epochs as the remedy. Capacity and
interference between objectives remain hypotheses, not established causes.

A useful controlled follow-up is a larger network trained on the same frozen
corpus, checking held-out value improvements rather than policy loss alone.

There are only 14–16 held-out games per board size. Positions within each game are
correlated; this historical validation set is not a new independent test set.
Overall means retain its board-size mixture. Losses are not playing strength, and
small checkpoint differences should not be treated as definitive rankings.
