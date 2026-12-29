# Offline policy/value training

This is a real SGF → Rust features → PyTorch training job, without ONNX.
It trains final score mean/uncertainty and ownership alongside policy/outcome, with
shared value/score features (`shared-gaussian-linear-v2`, linear score mean and
softplus uncertainty); see
[auxiliary supervision](auxiliary.md). Start **from scratch**: old policy/value-only
checkpoints and previous independent value/score checkpoints are incompatible and
have no migration path. It learns
from saved MCTS games; this command does **not** generate self-play or establish
playing strength. Use the separate [native neural self-play command](inference.md)
after exporting a checkpoint. Training loss and checkpoint selection are not
playing-strength measurements.

## First run

New training uses **schema 8**, with seventeen coarse planes on a cell-centered
`4N × 4N` grid: occupancy, three recent moves, connected group size,
per-group liberty area, liberty-center/footprint unions, and border ramps.
Nine exact fields include binary `splits_friendly_region`; legality is a separate
mask. Two global scalars add raster width and side-to-move-relative komi.
Self-play uses randomized komi; `--komi-stddev 0` fixes it. Rated games use fixed
komi. See [komi semantics](komi.md) and [current settings](constants.md#coordinates-and-inputs).
Start a fresh checkpoint and regenerate derived caches. Schemas 4–7 keep
their original inference/viewer contracts, not resume/warm-start compatibility.
See the [feature contract](features.md#schema-8-contract). Training starts only
when explicitly requested; validated source SGFs can be reused.

Policy comments use only compact `[SGF-coordinate, visits]` pairs, sorted most
visited first; `""` denotes pass. Legacy numeric-action objects are rejected, not
converted. Generate fresh SGFs for the restarted training; keep old campaigns
archived under their original frozen runtimes. See [replay format](features.md#sgf-replay-and-labels).

After `mise run setup`, generate a small corpus with policy visits and scored RE:

```sh
mise run selfplay -- --engine mcts --bootstrap-avoid-eyes --games 24 --sizes 9 --seed 100 --simulations 32 --output runs/bootstrap
mise run train -- --data runs/bootstrap --output runs/train-001 --device cuda --epochs 3 --size-weights 9:1,13:0,19:0 --steps-per-epoch 20 --positions-per-game 8 --validation-positions-per-game 4
```

Bootstrap eye guidance is optional, explicitly recorded, and restricted to
non-neural bootstrap search. Keep it disabled for neural self-play and evaluation;
see [search semantics](inference.md#search-semantics).

Use a new output directory, or omit `--output` to reserve
`runs/YYYYMMDD-HHMMSS-train` here automatically (UTC, collision-safe).
Explicit output paths remain literal; resume defaults to its checkpoint's existing
directory rather than allocating a new one. `--device auto` chooses CUDA when available,
otherwise CPU; `--device cpu` forces CPU. Inspect options with
`mise run train -- --help`. Architecture options include `--channels`, `--blocks`,
`--half-channels`, `--policy-hidden`, `--value-channels`, `--value-hidden`,
`--gpool-every`, `--gpool-channels`, and
`--chunk-size`. See [architecture defaults](constants.md#architecture-choices-for-a-new-model),
[optimizer settings](constants.md#optimizer-and-objective) and
[sampling and worker budgets](constants.md#how-much-of-the-selected-corpus-is-used).
Fresh networks use the two-resolution H trunk (`--half-channels 96`); use
`--half-channels 0` to train the full-resolution baseline. Resume and warm-start
retain the checkpoint architecture; start fresh to switch layouts.
`--gpool-every 0` disables trunk global pooling. Execution is FP32 eager;
memory use depends on batch size, feature buffers, and resolution. `--workers`
remains configurable; checkpoint-based runs retain saved worker settings unless
explicitly overridden.

The example deliberately limits the run. With omitted limits (all default to
zero), all eligible positions are candidates before board-mixture downsampling.
`--size-weights uniform` instead uses every eligible position once and evaluates
all held-out positions. Nonzero `--positions-per-game` chooses a fresh reproducible
subset each training epoch. `--validation-positions-per-game` chooses a fixed
seeded subset per held-out game. `--positions-per-epoch` uniformly samples a
global budget of training position references without replacement, before loading
features; sampling is seeded and refreshes each epoch. Zero (the standalone
default) disables it, and smaller pools are exhausted. The self-play loop uses a
[per-epoch position budget](constants.md#how-much-of-the-selected-corpus-is-used),
independently of its larger eligible replay window.
Validation is never capped by this option. `--steps-per-epoch` additionally caps
optimizer batches; otherwise an epoch exhausts the sampled stream. Final partial
batches are retained.

### Board-symmetry augmentation

New training/warm-start jobs default to `--augmentation d4`: one uniformly sampled
square symmetry (four rotations × reflected/not reflected) per position per epoch.
Coarse inputs, ownership targets, action coordinates and directional border fields
transform together. Candidate row order, policy indices/visits, legality, pass,
value and score are preserved. Augmentation uses an independent seeded RNG and
adds no position exposures. Validation is never augmented. Cached tensors remain
unchanged; transforms happen after decoding. Use `--augmentation none` to disable.
Resuming an older checkpoint without this option preserves its unaugmented recipe;
resuming a newer one restores its saved setting.

### Availability-capped mixtures and GPU microbatches

Historical saved recipes retain their sampling settings. Mixed-board
campaigns can opt into `--size-sampling available` with explicit `--size-weights`.
This allocates `--positions-per-epoch` across positive-weight sizes, caps each share
by its available positions, and redistributes shortfalls to sizes with spare data.
For equal weights, the target is equal positions, not equal games. Selection is
seeded, refreshed each epoch and without replacement **within** the epoch. Scarce
sizes do not shrink the entire epoch or cause synthetic repetition. A zero budget
uses all eligible positive-weight positions. Validation uses all such held-out
positions, not a balanced downsample. Actual counts remain `samples_by_size`.

This does not prohibit reuse across rounds. `available_positions_by_size` and
`replay_exposures_by_size` (sampled rows / available replay rows for this phase)
are saved in phase metrics and logged for training. These are per-phase exposure
fractions, not lifetime per-game reuse counters. Sampling policy is frozen on
strict resume; warm-start can change it.

`--batch-size` remains the logical optimizer batch size. Optional
`--microbatch-size-9 N` limits physical GPU batches to approximately
`max(1, floor(N * 38² / (H * W)))` positions, never exceeding the logical batch.
Zero disables splitting (the legacy default). Each logical batch remains one
optimizer update; gradients are accumulated with separate correct denominators
for enabled policy rows and all other rows, and clipping happens once per update.
Validation is split too; metrics and step caps count logical batches, while
`physical_batches` records actual forward batches. CPU prefetch stays bounded to
logical batches; only a physical batch is transferred to the device at a time.

The area limit is a configurable **heuristic**, not an automatic GPU benchmark or
OOM recovery mechanism: exact-action padding, architecture and density also matter.
38 is the default-density 9x9 raster width. BatchNorm sees physical batches, so
splitting is not numerically equivalent to a single larger forward pass even
though loss denominators and optimizer cadence are preserved. This setting is
frozen on strict resume. See [cg13's recipe](mixed-boards.md).

### Board mixture: six equal-weight sizes

New training/warm-start runs default to
`--size-weights 9:1,11:1,13:1,15:1,17:1,19:1`, matching cg13's six equal-weight
board sizes. Generation defaults to ascending order `9,11,13,15,17,19`. The old size-9-only
mixture remains available explicitly; changing defaults does not rewrite saved runs.
Weights control **actual positions**, not just loss multipliers. Surplus
positions are downsampled without replacement before extracting selected-cell
features, and homogeneous batches follow the weighted schedule. There are no
extra loss multipliers, duplicate synthetic samples or conditional action softmaxes.
This legacy `--size-sampling downsample` policy is distinct from the optional
availability-capped policy above.

The default weights give equal position shares across the available configured
sizes, subject to the selected sampling policy.
For explicit mixtures, very small budgets round; unavailable sizes
renormalize and tiny buckets retain coverage where possible. Zero weight excludes
a size, and unlisted supported sizes have weight one. At least one positive-weight
size is required in both train and validation. Actual `samples_by_size` is saved
and logged for both phases. These fractions are samples, not elapsed CPU/GPU time.

Weighted mode shuffles lightweight references within sizes and bypasses the dense
global `--shuffle-buffer` so early-step caps retain their intended board mix. It
can revisit a worker's game snapshot more often than contiguous uniform loading;
worker queues remain bounded. `uniform` retains the original exhaustive ordering
and dense shuffle-buffer behavior. Strict resume freezes this sampling option;
legacy checkpoints without it restore `uniform`, rather than silently changing an
old experiment. Warm-start/new runs use the six-size equal-weight mixture unless
otherwise specified.

**Random SGFs have no MCTS policy labels.** They are not silently assigned played-
move targets. The joint policy/value trainer uses only positions with
both real visits and a completed-game outcome. Randomized self-play's
`policy_weight: 0.0` positions still train outcome, score and ownership, but not
policy. Replay also accepts the legacy `train_policy` boolean. If neither field
is present, real visits still supervise policy. The trainer reports skipped unlabeled,
no-policy and duplicate games, and explicitly warns about draws and unlabeled/
truncated SGFs. Invalid moves, policies or scores fail rather than
being silently skipped. At least two eligible unique games in one resolution
bucket are needed to obtain a held-out set. Train board sizes are 9..19.

## Network names and cumulative progress

Checkpoints carry a `progress` record, inherited by warm-starts regardless of SGD
reset/keep. Readable names such as `cg1-b4c32-s1248000-d550347` identify:

- `cg1`: training family (`--network-family`, default `cg1`; inherited when omitted).
- `b4c32`: four residual blocks, 32 trunk channels. Two-resolution models add
  `h` and the half-resolution width, e.g. `b8c64h96` for H. Full architecture/head settings
  remain in the checkpoint and ONNX metadata.
- `s`: cumulative **optimized training rows**, including repeated rows across
  epochs and warm-starts. Validation rows do not increment it. This counts actual
  minibatch rows, not optimizer steps multiplied by an assumed batch size.
- `d`: cumulative **generated pre-move positions in this training lineage**,
  before position caps or board-mixture downsampling. Includes held-out positions,
  no-policy and truncated games, and generated games never selected for training.
  Unrelated runs, rating matches and random diagnostics outside the lineage do not count.

For standalone training, `d` counts all imported positions from previously unseen
canonical game IDs; copying or reintroducing ancestral games does not count again.
The loop instead tracks each planned generation job once, including
repeated games and games outside the training/validation windows. It supplies frozen totals/game IDs
in `generation-progress.pt` via `--generated-data`; this is orchestration metadata,
not a game-record sidecar. Checkpoints retain `data_game_ids` even for generated
games never selected for training, separately from the holdout ledger, so later
offline imports of those games do not count them again. An external orchestrator
can also supply `--data-positions`, but must use `--generated-data` to preserve
IDs for rows outside the corpus. Totals cannot be smaller than inherited progress
plus newly imported positions. Recovery copies do not create new generation.
One position is counted per played move (including passes), not per unique board.
A fresh random initialization starts separate `s=0, d=0` counters; chained runs
inherit their parent, even when the family name changes. Existing stored counters
are retained as historical baselines, not reconstructed retroactively.

Strict resume preserves the family/data total and advances `s` only for newly
completed training epochs. Rejection, optimizer reset, and window eviction cannot
reset these totals. Older checkpoints lacking counters produce names such as
`cg1-b4c32-sunknown-dunknown`; continuation does not invent ancestral totals.

Names appear in training logs, ONNX metadata, SGF `PB`/`PW`, and durable bundle
names/manifests. SGF root comments still carry full checkpoint hashes. Names are
for browsing, **not identity**: full hashes disambiguate checkpoints with identical
architecture/counters. Bundle directories retain their UTC datetime prefix and
short-hash suffix; inner epoch/checkpoint filenames stay stable.

## Data loading and validation

- Rust validates **every** move/policy in each SGF and checks scored RE against
  authoritative final scoring. Value targets are +1 for a win and -1 for a loss
  **or jigo**, for either player; the single value head is unchanged. SGFs and
  matching feature caches retain the actual draw result (0), remapped at loss time;
  no data rewrite is needed. Missing RE means no value label, even after two passes.
  New checkpoints/exports record `outcome_semantics: jigo-loss-v1`. Adopt older
  checkpoints via `--warm-start` (optionally keeping momentum), not strict resume.
- A canonical identity hashes board size plus decoded plays. Copies with changed
  names/comments/seeds cannot land in both train and validation. Duplicate games
  use one deterministic representative (lowest raw-file hash, then path).
- A seeded split holds out **whole unique games**, stratified by input resolution
  when a bucket has at least two games. Singleton buckets stay in training. Common
  openings may still occur in different games; positions are not globally deduped.
- Each background thread owns a persistent Rust process, which retains immutable
  pre-move snapshots of one validated game. A game is replayed/scored once per
  worker visit, not once per sampled position. Workers never touch CUDA.
- Position references are shuffled within board size and scheduled by the configured
  mixture; workers are consumed in stable round-robin order. In `uniform` mode, the
  original bounded dense shuffle buffer (default 8) mixes output. Positions are
  batched by actual resolution without spatial padding.
- A CPU producer prepares one queued **complete batch**, overlapping loading,
  D4 augmentation and collation with the previous batch's GPU work. Training and
  validation preserve the same sample order; SGD steps remain sequential. The
  queue holds one batch, with at most one more being prepared or awaiting enqueue.
  Step caps stop the producer without requesting an extra batch. Early exit and
  producer errors close the nested loaders before the phase returns.
- Each sample includes **all coordinates in every positive-target cell**, plus
  pass. The coarse denominator covers all cells/pass; local denominators cover
  complete legal cells. Zero-target cells require no exact work. This trains the
  [hierarchical cell proposal objective](network.md), not a visited-action softmax
  or the old dense policy. Ragged rows use false-legality padding, and sparse
  targets use zero-count padding with pass remapped to the batch's final column.

SGFs stay the primary game records. The Rust `features --inspect` command emits
metadata only. `features --serve` accepts local JSON request lines containing a
path, ply, density and expected file hash; replies are status-u8 / length-u64
framed CGFEAT02 tensors or UTF-8 errors. These are ephemeral IPC commands/tensors,
not JSONL game records. [Binary feature sidecars](feature-cache.md) are required
by default (`--feature-cache require`) for all selected training and held-out
games. Self-play builds them; imported corpora need an explicit cache build or
`--feature-cache auto` to prepare missing caches before epoch 1.
`--feature-cache off` opts out; `prefer` allows missing-cache live fallback. Stale or corrupt
caches fail clearly rather than being silently replaced. The target packet contract
changed; input feature meanings did not.

Corpora are immutable during a job. Workers check the inspected raw-file SHA-256
when loading a game, then serve that snapshot. Do not point a run at files being
rewritten by self-play. The implementation stores per-game snapshots, so unusually
long games consume more worker memory. Cell-feature packets are never retained as
an entire corpus in memory; optional sidecars are read one position at a time.
Their size depends on target-cell coverage. Reduce `--shuffle-buffer`,
`--batch-size`, or `--workers` for less host memory (`--shuffle-buffer` applies only
in uniform mode). Worker queues are bounded;
early epoch termination closes readers and reaps Rust processes.

## Checkpoints and resume

The schema-8 policy format is `centered-cells-v1`, recorded in checkpoint feature metadata
and both ONNX graphs. Old dense-policy checkpoints/bundles are incompatible:
start a fresh training run and export new models. Validated old SGF training data
can still be used. Cell budgets are runtime search settings, not training
architecture or checkpoint/export metadata; see [defaults](constants.md).
Historical checkpoint cell budgets are ignored when loading and omitted from new exports.

An epoch produces `epoch-0001.pt`, etc., plus atomic `latest.pt` and `best.pt`.
Best means the lowest held-out **joint loss** (policy CE + outcome MSE + weighted
score/ownership MSE), not playing strength.
The [loop's experimental matches](evaluation.md) measure playing strength;
[accepted publication requires explicit user approval](model-store.md#approval-operation), never
just a lower loss or a favorable match verdict.
Checkpoints contain weights and BatchNorm buffers, SGD momentum/state, optimizer
step count, completed epochs, RNG states, architecture/options, feature names,
existing compatibility marker/density, and an embedded corpus/split manifest.
No separate game-data manifest file is written.

```sh
mise run train -- --data runs/bootstrap --resume runs/train-001/latest.pt --epochs 5
# Continue with fuller training passes while preserving the same held-out set:
mise run train -- --data runs/bootstrap --resume runs/train-001/latest.pt --epochs 6 --steps-per-epoch 0 --positions-per-game 0
```

`--epochs` is a **total target**, not an additional count. Without it, a resume
runs one more epoch. Resume in the checkpoint's existing run directory; newer
epoch files prevent accidentally rewinding/overwriting progress. Training settings
are restored. Batch size, workers, shuffle buffer, training position/step caps,
learning rate, gradient clipping and policy chunk size may be explicitly changed.
Feature semantics/density, architecture weights, split seed/fraction and validation
sample selection and board-mixture policy must match. Changed eligible SGF contents/targets are rejected;
relocating an otherwise identical corpus is allowed.

Checkpoints are at **completed epoch boundaries**, after validation. Ctrl-C does
not save a partial epoch. Resume the latest completed one; if none completed,
start a fresh run directory. A `.train.lock` prevents concurrent writers; after a
hard crash, remove it only after confirming no trainer is alive. Writes use
same-directory temporary files plus atomic replacement. Existing epoch snapshots
are not overwritten. GPU training is not promised bitwise deterministic
(`grid_sample` backward uses atomics); unchanged single-thread CPU continuation
is tested against an uninterrupted run, including optimizer state. Changing
workers/device/batch settings can also change numerical or sampling order.

Load a trained model for later inference/export:

```python
import torch
from continugo_train.model import NetworkConfig, PolicyValueNet

saved = torch.load("runs/train-001/best.pt", map_location="cpu", weights_only=True)
model = PolicyValueNet(NetworkConfig(**saved["config"]))
model.load_state_dict(saved["model"])
model.eval()
```

Resume refuses incompatible feature definitions.

## Warm-start with changing training/validation windows

Use `--warm-start`, **not** `--resume`, when adding/removing self-play games or
changing training-window targets. It initializes a new run from an existing offline-training
checkpoint; it does not weaken fixed-corpus resume checks.

```sh
mise run train -- --data runs/bootstrap scratch/neural-001 --warm-start runs/train-001/best.pt --output runs/train-002 --epochs 3 --device cuda
# Explicitly retain the source's SGD momentum instead of resetting it:
mise run train -- --data runs/window-003 --warm-start runs/train-002/latest.pt --warm-start-optimizer keep --output runs/train-003 --epochs 2
# Continue this new run with its corpus unchanged:
mise run train -- --data runs/window-003 --resume runs/train-003/latest.pt --epochs 3
```

`--warm-start` and `--resume` are mutually exclusive. Warm-start uses a **new/empty**
output, automatically dated if `--output` is omitted; the source run is never overwritten. It can fork
from an earlier epoch or `best.pt` even when the source run has newer checkpoints.
The new run gets its own lock, log, epoch snapshots, `latest.pt` and `best.pt`.

### Initialization contract

- Copy **all weights and BatchNorm buffers**. Architecture and feature semantics,
  including sample density, must match. Policy chunk size may change without
  changing weights. No partial loading, feature migration or network resizing.
  The explicit exception is `--value-activation relu|leaky_relu`: a warm-start
  may change this parameter-free activation (leaky slope 0.1), keeping identical
  parameter names/shapes and optionally all SGD state with `keep`. The change is
  recorded under `initialization.value_activation_change`; omitted settings inherit
  the parent, including legacy ReLU. A strict resume rejects activation changes.
- Inherit training options by default, including learning rate, seed and sampling
  caps. Warm-start may explicitly override any training option except incompatible
  feature density; unlike resume, its split seed/fraction and validation sampling
  limits may change. Be explicit about caps when moving from a smoke run to a
  longer run.
- `--warm-start-optimizer reset` is the default: start fresh SGD state, without
  source momentum. `keep` restores momentum/state. In either mode, selected learning
  rate, momentum and weight decay apply; explicit overrides are not silently lost
  when loading optimizer parameter groups. This flag requires `--warm-start`.
- **Local epoch and optimizer-step counters restart at zero**, even with `keep`.
  Cumulative lineage sample/data counters are inherited, not reset.
  `--epochs` is the total target for the **new** run, default three; it is not an
  increment to the source epoch. New RNG states come from the selected seed,
  rather than restoring source RNG states. GPU backward remains nondeterministic.
- Reset best validation loss to infinity. Parent and child validation losses are
  not directly comparable across changing data; `best.pt` selects only among
  completed epochs in the new run, not against the parent's best loss.
- Embed `initialization` provenance in every new checkpoint: source path and
  SHA-256, source run/epoch/step and optimizer policy. Resume preserves it. The
  source file is loaded and hashed from the same byte snapshot. No metadata
  sidecar or new game-record format is introduced.

### Continuing with a leaky value head

```sh
mise run train -- --data PATH/TO/WINDOW-GAMES --warm-start PATH/TO/PARENT.pt --warm-start-optimizer keep --value-activation leaky_relu --output runs/leaky-recovery --epochs 1
```

This retains the learned policy/trunk, value weights, BatchNorm and SGD momentum;
it does not reinitialize the value head. The activation change allows gradients
through negative hidden preactivations. It is not a guarantee of immediate value
accuracy: inspect held-out error, prediction spread and value gradients, then
measure playing strength. Continue the new checkpoint normally, including in a
new self-play loop. Historical checkpoints/graphs still evaluate with ReLU unless
an explicit warm-start changes their activation. Features and natural-outcome
labels are unchanged.

### Holdout safety across training/validation windows

Blindly re-splitting overlapping data would put previously trained games into
validation. Checkpoints therefore carry a canonical-game-ID `split_history` ledger:

- All ancestral train/validation assignments stay pinned, including games absent
  from the current training/validation windows. A removed game keeps its split when reintroduced.
- New games are assigned deterministically with the selected seed, trying to fill
  the validation-fraction target per resolution after inherited holdouts. Existing
  assignments take precedence over that fraction; it is not an exact quota.
- Duplicates/changed comments still share one canonical game identity. A copied
  training game cannot become validation. The current corpus is still fully
  replayed, checked and deduplicated by Rust-backed loading.
- A window without both train and validation games **fails** instead of moving
  known training games into validation. Include suitable inherited holdouts or
  enough new completed games to create a holdout. Singleton new resolution buckets
  remain in training, as before.
- Older offline checkpoints without `split_history` are supported by deriving
  assignments from their embedded manifest. Invalid/conflicting history is
  rejected. The ledger stores IDs/splits, not tensors; it grows with the lineage's
  unique games and is not pruned when the training/validation windows shrink.

The current corpus/split manifest and fingerprint still describe only this run's
selected eligible games. A warm-started run's own `--resume` rejects changed data
and retains the same split, optimizer/RNG state and completed-epoch semantics.
Holdout losses remain diagnostics/model-selection metrics, not playing-strength
measurements or a fully untouched benchmark.

The standalone trainer does **not** generate games, select training/validation windows or
export a model. The separate [`mise run loop` supervisor](loop.md) orchestrates
these stages with frozen window selection and interruption recovery. Keep each
job's SGF inputs immutable; changing the corpus is allowed **between** warm-start
runs, not while a job is loading it.

## Loss plots

Metrics refresh automatically after every saved training epoch and completed
self-play batch. Loop trainers update their enclosing campaign's `metrics.png`
and `draws.png`; standalone trainers update their own output directory. Images
are atomically replaced; plotting failures warn without stopping training.
`mise run setup` includes plotting dependencies. To install them separately or
manually plot an offline job, loop output, or campaign:

```sh
.venv/bin/python -m pip install -e '.[plot]'
mise run plot-metrics -- --run runs/YYYYMMDD-HHMMSS-size9-training
# Optional output format/location:
mise run plot-metrics -- --run runs/train-001 --output runs/train-001/losses.svg
```

The default output is `RUN/metrics.png`; `.svg` and `.pdf` are also supported.
For loops/campaigns, the command also writes `draws.png` (or the chosen format)
beside the loss plot. `--draws-output PATH` overrides its location. Draw proportions
come from an atomic read-only `loop.pt` snapshot, counting actual generated games,
not deduplicated window games. Only fully recorded self-play batches are included;
fast-finishing draws otherwise bias partial iterations. Reference/arena games are
excluded. The denominator includes all games in a batch; truncations are unknown,
never counted as draws, and plotted separately when present.

Losses come from `training.log`, using train/validation total loss, policy
cross-entropy, outcome MSE, score MSE and ownership MSE for epochs with a logged
checkpoint save. Live partial
epochs are omitted. Resumed logs and numbered training attempts are combined by
local epoch, with the latest saved occurrence taking precedence, rather than
counting repeated epochs twice. It does not load checkpoints or alter training.
The command can also manually regenerate the automatically maintained plots.

Epochs are stitched across jobs, with round labels/boundaries and separate line
segments at window changes. Missing/unlogged epochs or jobs cannot be recovered
from logs alone. These are not fixed-corpus learning curves: changing training/validation windows can
change loss without a change in playing strength.

## Measurements

`training.log` and stdout report policy cross-entropy, outcome/score/ownership
MSE, score MAE/bias and prediction spread, sample/batch
counts, end-to-end positions/s, loader wait, compute-plus-transfer time, CUDA peak
live allocation/reservation and parent peak RSS. `samples` counts all sampled
positions; `policy_samples` counts positions with positive policy weight.
Policy CE is normalized by total policy weight within each batch and phase;
a zero-weight batch has differentiable zero policy loss and full other losses.
A phase with no enabled positions reports zero policy CE and `policy_samples=0`,
not evidence of a perfect policy. Other head metrics use all sampled positions;
`loss` averages the actual per-batch joint objective by batch sample count.
Metrics are weighted by **positions**, not batches, so leftovers do not bias validation. CUDA timings synchronize. Phase
elapsed time includes loader startup/shuffle fill and shutdown of prefetched work;
wait and compute subtotals need not sum to it.

PyTorch memory excludes driver context and other native allocations; reserved
memory is reported separately from live tensors. Parent peak RSS is the process
lifetime high-water mark including Python threads, **not** Rust child RSS. More
workers/buffering use more memory, including the complete-batch prefetcher.
Prefetching does not promise bitwise-identical CUDA updates, even with identical
input payloads. Feature extraction and binary transport are
included in end-to-end timings; historical measurements belong in
[benchmarks.md](../benchmarks.md). The [pipeline profiler](profiling.md) also
measures synchronized transfer, encoder, scorer, loss/backward/optimizer and
per-worker extraction/serialization/IPC/decode stages. Diagnostic memory includes
Rust child lifetime RSS peaks and sampled process-tree GPU driver memory, with
explicit overlap/peak limitations. It saves no training checkpoints.
