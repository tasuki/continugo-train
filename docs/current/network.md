# PyTorch policy/value network

**Schema 8 inputs: 17 coarse planes and 9 exact fields (fresh-training default).**
Three antialiased recent-stone-disc planes follow friendly/enemy stones, newest
first (enemy, friendly, enemy); passes consume blank slots. Group size
and total per-group liberty area use capped log scaling, saturating at 100.
Exact legality and resulting group size are removed; the separate legality mask
is unchanged. Both spatial liberty representations and exact splitting remain.
Schema 8 uses a cell-centered grid and border ramps. Schemas 4–7 keep their
original inputs for inference; schema-8 training starts fresh. See the
[schema-8 feature contract](features.md#schema-8-contract).

## Architecture

Fresh models use [prototype H](../history/2026-12-25-nn-architecture/architecture.html#prototype-h).
A 3×3 stem and R1 run at full resolution and 64 channels. The R1 output is both
an unmodified detail bypass and the input to 2×2 average pooling (ceil mode,
excluding padding). A bias-free 1×1 convolution expands the pooled features to
96 channels for R2–R8, with global pooling in G3 and G6. A second 1×1 convolution
reduces back to 64 at half resolution, then bilinear resize (`align_corners=False`)
restores the exact detail shape. The two paths add before final BN/ReLU. Heads,
feature semantics and the ONNX encoder/scorer interface are unchanged.
`half_channels` is saved in the architecture config; zero (including old
checkpoints that omit it) keeps all blocks full-resolution. One-block models
have no deep path.

Schemas 7 and 8 project two [global scalars](komi.md#schema-7-scalar-contract), raster
width/100 of the original input and signed komi/SZ², to each path's channel width.
Each path shares its projected bias across its blocks, added after the first
BN and before ReLU in every residual branch (`global_conditioning="residual"`).
This conditions spatial processing throughout the trunk without changing shortcut
paths or immediately normalizing away the scalar signal. Older checkpoints missing
this config field retain head-only conditioning. Komi is a separate ONNX encoder
input, not a spatial plane. Pre-komi
schema-7 checkpoints/exports must be discarded; start fresh.

`PolicyValueNet` uses **pre-activation** residual blocks; see
[architecture defaults](constants.md#architecture-choices-for-a-new-model) for widths,
block count and pooling configuration:
`BN → ReLU → Conv → BN → ReLU → Conv → add shortcut`, with no activation
following the addition. A bare 3×3 stem precedes the blocks; final BN/ReLU
precedes the heads. `residual_activation="pre"` is saved
in the network config; older checkpoints without it retain post-activation behavior,
including on resume/warm-start. Train fresh to use the new default.
Periodically, blocks additionally use learned global pooling (`global-pooling-v1`).
From the first BN/ReLU output, a parallel 3×3 convolution → BatchNorm → ReLU
produces global features; concatenated spatial mean/max are linearly
projected to the block width and broadcast across the local branch, after its second
BatchNorm and before ReLU and the second convolution. Later spatial
layers can therefore condition local decisions on whole-board context, rather
than leaving global information only to the output heads.

`--gpool-every` and `--gpool-channels` configure the interval and width;
`--gpool-every 0` disables trunk pooling for ablations. Block numbering is one-based.
This follows KataGo's pool/project/broadcast mechanism, not its exact architecture:
we omit the board-size-scaled mean, since raster dimensions also depend on feature
density. No board padding/mask is needed; training batches share raster dimensions.
One set of weights handles multiple spatial resolutions; batches group matching
resolutions. A shared value/score branch projects the trunk to its configured
spatial width with leaky-ReLU, concatenates spatial mean/mean-square/max, and
maps the pooled features to its configured dense width. Separate scalar outputs predict side-to-move outcome,
score mean and score standard deviation. Ownership projects the shared spatial
features to one channel. Pass independently uses global trunk pooling.

The coarse policy adds local spatial and broadcast pooled-global features, then
applies ReLU before its linear 1×1 cell readout (`coarse_activation="relu"`).
This lets global context change relative cell preferences rather than only adding
a uniform placement-logit offset. The fine-coordinate scorer is unchanged.
Older checkpoints missing this setting retain the linear coarse readout.

The shared dense layer uses linear → activation. Outcome uses linear → tanh;
score mean uses a **linear** output, and score uncertainty uses **softplus + 0.001**
without an upper cap. Scores are net board-area units, with no komi-dependent
denominator or clipping. Its checkpoint setting
`value_activation` is `relu` or `leaky_relu` (fixed negative slope **0.1**).
Fresh models default to `leaky_relu`. The `shared-gaussian-linear-v2` architecture requires fresh schema-7 training;
bounded-score schema-7 checkpoints are incompatible. Legacy schema-4/5/6 exports
retain their original `shared-gaussian-v1` tanh/sigmoid heads.
A parameter-free activation change is supported by an explicit training
warm-start, preserving all weights and optionally SGD momentum; strict resume
cannot change it. It does not change the policy head, feature schema or parameter
shapes. Activation choice is recorded in checkpoint and ONNX metadata.

The network also predicts **final score and ownership** using authoritative
completed-game targets. Score predicts a mean and uncertainty; ownership has the coarse raster
resolution and is training-only. See [auxiliary supervision](auxiliary.md) for
labels, losses, search utility and diagnostics.

The coarse raster follows the [feature-density setting](constants.md#coordinates-and-inputs).
Schema 8 uses equal-area cells, with axis index `x * resolution // 1000`.
Earlier schemas use nearest-sample cells with `(x * (resolution - 1) + 499) // 999`.
Both partition coordinates 0..999 exactly; rules decide placement legality.

A cheap learned head scores every cell. Inference selects top-ranked cells plus
pseudorandom remaining cells, controlled by runtime search settings, not network
architecture or bundle metadata (see [cell-count defaults](constants.md)).
Expensive self-play uses 32 top + 16 exploratory cells; cheap self-play, rated
and all other play use 32 + 0. Self-play flags `--top-cells` and
`--exploration-cells` override the cheap budget; matching `--policy-...` flags
control expensive searches. Top counts must be positive; exploration may be zero.
Exploration uses
the game's search RNG seed and position, independent of batching/cache order.
Thus different games can explore different cells even at the same opening.

Default schema-8 inference uses the [geometry proposal policy](geometry-proposals.md)
to choose coordinates inside selected cells; only those coordinates receive
exact move analysis. It reuses the same encoder/scorer without changing the
training contract. Legacy schema-4 models and `infer --complete-cells` analyze
every integer coordinate inside selected cells. No overlapping windows or full-board exact scan. Within each cell,
the coordinate scorer bilinearly samples 16-channel projected coarse context,
adds a shared linear projection of nine exact features, applies ReLU, and reads
out a scalar. Schema-7/8 column 4 is binary `splits_friendly_region`: using actual
child survivors, does placing the new stone split one friendly-bounded
available-center region into at least two nonempty components? Exact integer
scanline connectivity retains narrow splitting moves; there is no per-candidate
area integration or raster dilation. This is a learned geometric input, not an
explicit eye reward or proof of life. Exact features are never interpolated. Pass is always
available. Legacy schema-4 models retain ten exact features.

Parameter counts depend on the checkpoint's configured widths and feature schema;
use the model benchmark below to inspect a particular configuration.
Region indices are shared within a position; exact captured-survivor indices use
a bounded cache. See the [feature definition](features.md#binary-splitting-predicate)
and [replacement costs](../history/2026-11-08-friendly-region-splitting.md).
The synthetic benchmark below preallocates exact inputs and does not measure
extraction cost.

## Probabilities and training objective

The coarse softmax covers **all cells and pass**. Each nonempty cell has a local
softmax over all its exact legal coordinates for training. Training uses hierarchical weights
`P(cell) * P(coordinate | cell)`; pass uses its global coarse probability.

Native inference preserves this **global pass/placement split**. Let `S` be the
selected cells containing at least one retained legal coordinate, and `p = P(pass)`.
Native local probabilities are normalized over each cell's shortlisted legal
coordinates, not the complete training domain:

- Pass retains probability `p`.
- Selected cells divide the entire placement mass `1-p`, proportional to their
  coarse weights: `P(move) = (1-p) * P(cell)/sum_S P(cell) * P(move | cell)`.
- Illegal/unselected coordinates remain unavailable. If `S` is empty, pass has
  probability one; this is not proof that the whole board has no legal placement.

Do **not** normalize the selected hierarchical weights together with pass: dropping
placement cells that way artificially boosts pass (for example, 10% can become
74%). Computation uses stable log probabilities for both strata. This remains a
selective policy, not an exhaustive full-board legal softmax. Cell selection
changes placement locations, not the learned pass/placement balance.

Training uses genuine sparse MCTS visit counts and natural game outcomes:

- Coarse cross-entropy uses visits summed by cell, with pass separate; its
  denominator always covers the entire coarse grid and pass.
- Local cross-entropy uses every legal coordinate in each target-bearing cell,
  weighted by that cell's fraction of total visits. Rust extracts **complete cells
  containing positive placement targets**, not just visited coordinates. Cells
  with zero target mass need no exact features, so their omission introduces no
  sampled-denominator bias or importance correction.
- Value MSE has equal configured weight to total coarse-plus-local policy CE.
  Policy CE uses the per-position `policy_weight`, normalized by the batch's total
  policy weight (zero loss when the total weight is zero). Value uses all sampled
  positions; Gaussian score NLL and area-weighted ownership MSE do too, using the
  [objective coefficients](constants.md#optimizer-and-objective).
  See [loop budgets](loop.md#randomized-policy-search-budget).

`joint_loss` adds the auxiliary terms to `hierarchical_policy_value_loss`, which
implements this factorized proposal objective.
It does **not** apply another candidate-only softmax. The objective is not the
inference-time CE: inference conditions placement on selected nonempty cells and
shortlisted coordinates while preserving the global coarse pass probability. Coarse proposals can put mass on empty
cells during learning; no claim of an exhaustively legal-normalized distribution
is made. Illegal positive targets are rejected. Ragged batches pad exact rows with
false legality and remap pass to the final column; pass-only targets need no rows.

Compared with a single candidate-union softmax, this hierarchy provides direct
whole-board supervision for selection without scoring a million exact moves or
estimating their partition function. Coverage and playing strength require validation.

## Format and benchmarks

Checkpoint and ONNX metadata require **`centered-cells-v1`** for schema 8 and
**`cells-v1`** for older schemas. Schemas 7 and 8 use value version
**`shared-gaussian-linear-v2`** and trunk version **`global-pooling-scalars-v1`**
(older schemas retain `shared-gaussian-v1` / `global-pooling-v1`).
The trunk change requires fresh training and new exports. The old dense
policy is not supported: start fresh training and export new graphs. Existing
validated SGF visit/outcome records remain usable. New training uses feature
schema 8 with seventeen coarse planes: antialiased occupancy, three recent-move
locations, connected group size, spatial liberty centers/footprints, per-group
total liberty area and borders;
no capturability flags. Schema-4 score/ownership inference and viewing explicitly preserve all
twelve original coarse inputs and ten exact fields. Schema-5 inference/viewing uses
its own twelve coarse planes and eleven exact fields, restored from Git commit
`71f8daf`. Mixed-schema arenas extract inputs independently for each model;
Schema-6 inference keeps fourteen coarse planes and nine exact fields, without
history. Earlier-schema checkpoints/tensors cannot initialize schema-8 training. Metadata names
and widths must match the selected numbered schema.
See [features](features.md).
The pass-preserving normalization correction changes native execution only, not
weights, features, graph outputs, or the training objective. Schema-7/8 exports additionally require `targets: final-area-komi-v2`; old policy/value-only
checkpoints/graphs are incompatible. Changed native fingerprints require a new
loop rather than replacing a running loop's frozen binaries. The new loop uses
the same shared model store and global rating table.

```sh
mise run model-bench -- --device cuda
mise run model-bench -- --device cpu --top-cells 16 --exploration-cells 4
```

The synthetic benchmark reports coarse encoding/proposals, selected-cell scoring,
combined inference, coarse backward/SGD, and hierarchical policy/value training.
Exact inputs are preallocated; it excludes Rust extraction, transport, proposal
selection, and game search. `--actions` supplies an approximate coordinate budget,
rounded to complete cells. Timings are not end-to-end playing strength; retain
measurements in [benchmarks](../benchmarks.md).

Training/checkpoint contracts are in [training](training.md); native execution and
search sampling are in [inference](inference.md). Execution is FP32 eager (PyTorch
2.7.1 / CUDA 11.8 for the local Pascal GPU), without mixed precision or compilation.
