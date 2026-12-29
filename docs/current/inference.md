# Native inference and search

Rust MCTS uses CPU/CUDA ONNX inference with shared authoritative rules. Python
launchers select runtime/library paths; search runs in-process in Rust. Browser
execution is not integrated. Use [training](training.md) to produce a checkpoint.

## Run

```sh
mise run setup-gpu
mise run export -- --checkpoint runs/train-001/best.pt --output scratch/model-001
mise run neural-selfplay -- --model scratch/model-001 --games 3 --sizes 9,13,19 --seed 200 --simulations 8 --max-moves 64 --output scratch/neural-001
```

`mise run setup` installs inference dependencies; an existing environment can use
`.venv/bin/python -m pip install -e '.[inference]'`. Use fresh output directories.
Omitting `--output` reserves UTC-dated `scratch/YYYYMMDD-HHMMSS-export/model`,
`-selfplay`, or `-arena` paths with collision counters. Explicit paths are literal;
`--output -` previews neural SGFs on stdout. Bare Rust baseline self-play defaults
to stdout and needs no inference runtime.

On-disk self-play automatically builds [training-feature sidecars](feature-cache.md)
for completed MCTS/neural games after generation. This post-generation step uses
the project's Python and Rust feature binary; `--no-feature-cache` opts out. Random,
truncated and stdout-only games are not cached. Arena/rating games are unaffected.

CUDA is the default; `--device cpu` needs no `setup-gpu`. The latter installs ONNX
Runtime GPU 1.20.1 / CUDA 11.8 / cuDNN 8.9.6 in `.venv/ort-gpu/`, reusing PyTorch's
CUDA 11 libraries without replacing PyTorch/cuDNN or CPU ONNX Runtime 1.22.1.
The Rust binding targets API 1.20, compatible with CPU 1.22.1. Official newer GPU
wheels target newer CUDA; see the [compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
Installation targets Linux; other platforms require a compatible supplied runtime.

An explicit CUDA request fails if provider setup fails; there is no whole-session
CPU or unguided fallback. Shape/control operators may run on CPU. Execution uses
FP32, TF32 disabled, heuristic convolution selection, and a 2-GiB CUDA arena limit
per session—not total process/device memory. CPU thread spinning is disabled.
Rules, feature extraction, normalization, and sampling remain on CPU.

For standalone binaries, set `ORT_DYLIB_PATH` or `--ort-library` to a compatible
runtime and supply its dependency paths:

```sh
export ORT_DYLIB_PATH="$(.venv/bin/python -m continugo_train.export --runtime-path)"
cargo run --locked --release -- --engine neural --device cpu --model scratch/model-001 --sizes 9 --simulations 8
```

## Model bundle and verification

Export atomically publishes two opset-17 graphs as one new directory:

- `encoder.onnx`: coarse inputs plus schema-7/8 `komi: [batch]` scalar → projected spatial context, cell logits, pass
  logit, outcome value, normalized expected final score and score standard deviation
  (`score_stdev`, in normalized-area units), and side-to-move-relative ownership
  `[B,H,W]` for the useless move penalty; see [auxiliary supervision](auxiliary.md).
- `policy.onnx`: context + exact candidate features + per-position int64 IDs `[B,N]` →
  raw placement logits. Batch, spatial, and candidate axes are dynamic.

Both graphs embed matching feature definitions, density, architecture, checkpoint
hash, and epoch. Schema-7/8 models have seventeen coarse planes, including
three recent-move location markers immediately after occupancy, and nine exact
fields. Schema 6 retains fourteen coarse planes and nine exact fields, without
history. Schema-5 models have twelve coarse planes: antialiased
occupancy, connected group size, spatial liberty centers/footprints and borders,
without scalar liberty area or capturability flags. Their eleven exact fields
include binary `splits_friendly_region`; the user-authorized revision of unused
schema 5 rejects the former footprint feature metadata. Existing schema-4 score/ownership models keep all twelve
original point-sampled inputs, selected explicitly from this metadata.
Re-exporting does not upgrade or truncate a model's inputs. There is no metadata sidecar. Loading rejects incompatible
metadata or mixed graph pairs. Schema 8 requires `centered-cells-v1`; earlier
schemas keep `cells-v1`. Schemas 7 and 8 use `shared-gaussian-linear-v2`,
`final-area-komi-v2`, and `global-pooling-scalars-v1`; older schemas retain
their bounded `shared-gaussian-v1` heads. Old schema-7
bundles must be retrained/re-exported. Chunking avoids rerunning the encoder; default
chunks are 65,536 coordinates. See [features](features.md) for input semantics.

Export verifies eager/ONNX parity across default resolutions, batch sizes, and
candidate counts. Native tests compare selected-cell probabilities, legality, values,
neighboring coordinates, chunks, and value-only queries on CPU/CUDA. The
checkpoint—not ONNX—is the trainable/recoverable artifact.

## Diagnostics

```sh
mise run infer -- --model scratch/model-001 --sgf FILE --ply 1
mise run infer -- --model scratch/model-001 --sgf FILE --ply 1 --value-only
mise run infer -- --device cpu --model scratch/model-001 --sgf FILE --ply 1 --warmup 1 --iterations 3
```

Stdout is a numeric JSON report, not a game record. `--actions` selects printed
log probabilities, not evaluated coordinates. Diagnostics use the same selective
policy as search; illegal **and unselected** scores print as null. `cells` lists
selected nonempty cells; `policy_mass` is the sum of the returned inference
probabilities (approximately one, including pass). Pass keeps its global coarse
probability whenever a selected legal placement exists; otherwise it is one. `--value-only` skips all
cell selection and exact scoring.
Set `CONTINUGO_ORT_PROFILE` to an existing directory for encoder/scorer runtime
profiles, including actual operator placement. Timers exclude warmup/model load.
`--profile-json` adds structured stage counters and total query seconds to stdout;
ordinary diagnostic JSON remains unchanged. Self-play can write run totals with
`--stats-json NEW_FILE`. For representative positions plus real training/self-play,
use the [pipeline profiler](profiling.md).

For a visual per-move dashboard with embedded images, all input planes and heads,
use the [self-contained neural game microscope](nn-viewer.md): `mise run nn-view`
for existing SGFs, or `--nn-html --nn-checkpoint FILE` on self-play/arena. This
opt-in checkpoint replay includes ownership and all intermediate feature views.

## Feature extraction and context caching

- `--feature-threads 6`: bounded Rayon pool sharing one immutable prepared position;
  disjoint rows match serial extraction bit-for-bit. Set one for a serial control.
  This is separate from ONNX `--inference-threads` / diagnostic `--threads`, whose
  default is one. Native self-play and `infer` use mimalloc. The standalone feature
  exporter remains serial per process; training uses multiple loader processes.
- `--cache-bytes` (see [resource defaults](constants.md#parallelism-and-memory-limits)): host-side LRU of encoded spatial context, cell logits,
  pass logit, value, ownership and exact per-group proposal geometry. A value query populates
  context reusable for subsequent value/policy work without generating proposals.
  Keys use exact immutable Game equality, including record/turn/pass history,
  within one frozen model/backend/density. Reconfiguration clears it; terminal
  queries are rejected before lookup. There is no approximate or cross-model reuse.
- There is **no entry-count limit**. Spatial, cell-logit, ownership and retained
  geometry payloads count against `--cache-bytes` and a process-wide retention
  budget shared with reusable buffers (controlled by
  `CONTINUGO_RETAINED_MEMORY_BYTES`). Hash-indexed lookup still verifies exact
  Game equality; LRU links and metadata slots are reused. Game keys, metadata,
  unpooled working allocations and allocator overhead are outside this accounting.
  Oversized contexts are not cached; `--cache-bytes 0` disables caching. Raw
  coarse rasters, dense exact rows, and million-action logits are not cached.

Warmup retains cache contents, so repeated queries may report zero encoder calls.
Use `--cache-bytes 0` for uncached timings. Encoded context stays host-side;
CPU preparation and model execution use a bounded pipeline. See
[memory pools](memory-pools.md) for shared-budget accounting and diagnostics.

## Search semantics

Search defaults to `1.0*outcome + 0.1*static + 0.3*dynamic`, with independent
additive utility factors. Static/dynamic scores are Gaussian expectations of
bounded arctan curves, centered at zero / near the root expected score, with
widths 2 / 0.75 times sqrt(board area). The dynamic center moves 20% toward zero,
capped at its width, and remains common across all branches of one search.
See [score utility](auxiliary.md#search-utility) for integration, perspectives,
configuration and migration. `--score-weight` is no longer accepted.
Terminal, neural and completed-rollout values share the objective. Known terminal
jigos count as a loss for both players; search preserves the outcome-factor
penalty through backups instead of negating it. With zero center and default
factors an empty-board jigo is -1 for each; a nonzero center can also contribute
opposite dynamic score terms. Ordinary neural leaves retain sign-flipping,
assuming negligible unobserved draw probability; no network head is added.
Actual results and ratings still count jigo as a draw.
Old independent value/score ONNX graphs are rejected; retrain from scratch.

Neural and unguided `--engine mcts` share PUCT, progressive widening, side-to-move
backup signs, terminal scoring, and visit-count move sampling. Terminal outcomes
override estimates. Default nonterminal leaves use neural values or neutral
unguided values. Selective policies are deferred until node expansion; their dense
vectors are discarded after candidate sampling. Neither search applies the direct
random reference's hard eye filter by default. Neural search has a soft root-only
small-eye surcharge.

### Value-weighted backups

Both searches rebuild node values from current child aggregates plus the node's
retained direct leaf evidence. Replies bad for the player choosing them receive
less backup weight, rather than permanently diluting ancestors with every old
simulation return. For child evidence count `n`, use
`stdev = sqrt(1e-8 + 1/(1.5*sqrt(n)))` and multiply its weight by
`sqrt(StudentT3CDF((Q - visitWeightedMeanQ)/stdev) + 0.0001)`.
`Q` is from the choosing player's perspective. Normalize child weights back to
their total known-evidence count; direct leaf evidence keeps its original weight.
The same weights apply to the shared jigo penalty. Unknown rollouts add no evidence.

This adapts KataGo's [bad-child weighting][kg-value-backup] with exponent 0.5;
we evaluate the Student-t(3) CDF analytically rather than through a lookup table.
There is no minimax override, visit subtraction, policy-target pruning or new flag.
Real visits still drive PUCT exploration, widening, move selection and training
targets. Mandatory exploration and candidate sampling remain unchanged: an
opponent capture absent from the candidate queue cannot be rescued by weighting.
See the [comparison report](../history/2026-12-14-value-weighted-backups.md).

[kg-value-backup]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchupdatehelpers.cpp#L428-L514

### Useless move penalty

`--useless-move-penalty-points` configures the neural search penalty (zero disables
it); see [penalty defaults](constants.md).
Ownership is a heuristic for uselessness, not proof; this applies at any game stage.
For each placement, the cost in board points is
`maximum * clamp((abs(root ownership) - 0.95) / 0.05, 0, 1)`.
Passing costs nothing. In friendly territory only, the cost is waived when the
placement's four-connected >95%-friendly raster region overlaps any enemy stone's
physical disc. Opponent-owned placements have no capture/cleanup exemption.
Stone/pixel overlap uses clipped pixel control volumes, not just stone centres;
there is no configurable proximity radius, Benson analysis, or liberty calculation.
Ownership is an expected signed final-ownership prediction, not calibrated confidence.

The mask is built once at the root, with constant-time candidate lookups. Each
expanded root edge caches its cost. Point deductions are converted using the
**difference in expected static+dynamic score utility** at the root score estimate,
holding uncertainty and center fixed. Thus conversion depends on margin, board
size and uncertainty; outcome is untouched. Equal point deductions share cached
conversions. Root PUCT subtracts that cost from Q without changing priors or backing
costs into value evidence. The preference vanishes when both score factors are
zero. Deeper nodes are unpenalized.

Self-play, rated evaluation and the human-facing search worker share this setting.
Policy visit targets reflect the preference; score/value/ownership labels and SGF
results remain authoritative and unpenalized. Unguided MCTS has no ownership
prediction and does not apply it. Search settings/ratings protocols record the
maximum cost, including zero for disabled comparisons.

New exports add a small ownership head to the existing encoder execution (also
on leaf contexts); no extra trunk pass or inference request is made. Ownership
rasters share the bounded context cache. Old bundles without ownership output
skip the ownership-based preference even with a nonzero configured maximum.
No existing bundle needs changing.
New exports apply it by default; `--useless-move-penalty-points 0` disables it there too.
Optionally re-exporting old weights enables it without retraining or a feature-schema
change. The recorded maximum is a configured setting; effective application also
depends on whether each model bundle exports ownership.

Neural search adds a fixed **0.5 board-point small-eye surcharge** to the
ownership cost of a legal noncapturing placement that fills an own small eye.
It converts the combined point cost to utility at once. The surcharge does not
require an ownership output and still applies when the ownership penalty is disabled.
One lazy `SmallEyeAnalysis` is shared per root; placements are checked at expansion
and the cost is cached on the edge. Pass and captures get no eye surcharge.
Deeper nodes, priors, legality, and backed-up values are unchanged. Outcome-only
search skips eye analysis entirely. Neural SGFs record the fixed amount as
`small_eye_penalty_points` in the root comment.

For fresh bootstrap data only, `--engine mcts --bootstrap-avoid-eyes` rejects
noncapturing own-small-eye fills from placement proposals throughout the tree,
using shared `SmallEyeAnalysis`. Captures, connections between distinct groups,
larger pockets and pass remain available. The flag is recorded as
`search.bootstrap_avoid_eyes: true` in SGF root comments; when disabled the field
is omitted. It changes proposal guidance, not rules, neural legality masks,
visit accounting or outcome labels. Neural search and evaluation reject this
guidance; combining it with rollout evaluation is also rejected.

### Exact terminal-pass checks

Both searches treat pass as an ordinary PUCT action:

- A terminal second pass has exact utility available even before selection, but
  no visits are invented. Winning does **not** force it or suppress alternatives;
  a higher-utility continuation may be preferred.
- Losing passes likewise compete normally. A placement's existence does not
  make it better than passing; utility can favor avoiding a larger loss.
- A first pass is evaluated through search, not by assuming an opponent pass.
  Being ahead does not prove a first pass wins: the opponent need not pass back.
- Opening draws remain legal; incomplete placement sampling never proves all
  moves lost. Only terminal hypothetical games are scored, not unfinished territory.

### Optional standalone rollout evaluator

Self-play/arena accept `--rollouts N` (default zero), replacing new-leaf estimates
with N legal playouts; a neural model then supplies policy only to search.
Post-move SGF display annotations still query its outcome/score heads independently.
`--rollout-max-moves 512` caps each playout without forced scoring.
Completed rollouts use the same outcome/score blend as search.
`--rollout-pass-probability 0.03125` controls passes; other moves use bounded
full-domain legal proposals. Exhausting attempts passes but does not prove there
are no legal placements. Winning passes are not forced.

There is no eye filter. Only naturally terminal playouts supply values; capped
ones stay unknown. With none complete, selection falls back to neutral lack of
evidence. Completed-only estimates can be censored. Root comments record settings
and `rollout_stats`; hypothetical games are not extra training rows. The supervised
loop/rating protocol does not expose rollouts. `arena --unguided --reference-random`
compares unguided search against the direct reference without ONNX.

### Huge-action-space adaptation

Expanded nodes select top-ranked coarse cells plus exploratory cells (see
[cell-count defaults](constants.md)), then generate direct geometric proposals
inside them for schemas 5–8. Only
those proposals receive exact legality/features. Legacy schema-4 models and
`infer --complete-cells` analyze complete selected cells. Cells do not overlap. Exploration is seeded from each tree's RNG, so opening coverage can
vary across games without depending on queue/batch order. Cell budgets belong to
runtime search configuration, not the network or exported bundle. Cheap self-play,
rated, human and diagnostic play use 32 top + 0 exploratory cells; expensive
self-play uses 32 + 16. Self-play can override these per query with `--top-cells`,
`--exploration-cells` and matching `--policy-...` flags. The tier applies to roots
and descendants, independently of cached encoder contexts. Historical bundle cell
budgets are ignored by current inference; frozen campaign binaries are unchanged.
Expensive policy-training self-play roots apply
[coarse-cell Dirichlet noise](constants.md#search-effort-and-action-selection)
before cell selection and use those same weights for placement priors. Pass mass,
within-cell scores, cheap moves, descendants and evaluation are unchanged.

Pass retains its global coarse probability. Selected nonempty cells share the
entire remaining placement mass, proportional to coarse cell weights and exact
within-cell legal probabilities. Conditioning only the placement stratum avoids
boosting pass merely because cells were pruned. All-unselected/all-illegal
placements mean pass only, not proof that the board has no legal moves. See
[network](network.md) for the formula and unchanged training objective.

Finite candidate search then approximates PUCT **within that selected domain**
using stratified importance sampling ([Sampled MuZero](https://arxiv.org/abs/2104.06303)):

1. Let `P` be placement mass and `r(a) = p(a)/P` its conditional policy.
2. Draw a bounded reservoir from `q(a) = epsilon/L + (1-epsilon)*r(a)`, where `L`
   is the selected legal-coordinate count. `--independent-exploration` configures
   `epsilon`; see [search defaults and bounds](constants.md#search-effort-and-action-selection).
3. Sample with replacement; merge duplicates but retain multiplicity. Candidate
   weight is `multiplicity * r(a)/q(a)`. Deduplicating without counts changes the law.
4. Admit candidates in first-sampled order under progressive widening. Their priors
   share `P` proportional to those weights; pass retains its global coarse mass.
   If weights underflow to zero, admitted placements share mass uniformly.
5. Every newly admitted coordinate gets a real leaf evaluation, even with tiny prior.

A tiny candidate softmax would over-weight pass; weighting policy-sampled moves by
policy again would double-count it. The correction avoids both mistakes but remains
a finite-sample approximation, not exhaustive search. This correction concerns
sampling within the available domain; it does not recover omitted cells or
coordinates omitted by geometry proposals.

### Geometry proposals

Schemas 5–8 default to direct **Extend (including Hug) / Join / Capture /
Random** proposals (`geometry-v2-frontier`), with a
[soft per-cell budget](constants.md#candidate-domain-choices). This applies to
neural self-play, arena and `infer`. `infer --geometry-budget N` changes the budget;
`infer --complete-cells` restores complete-cell analysis for reference comparisons.
Legacy schema-4 models retain complete-cell behavior. Coarse top/exploratory cells are unchanged; no proposal can leave
those cells. Group-level reasoning retains complete exact liberty spans from
coarse extraction, including out-of-cell liberties. Geometry memory counts toward
the context LRU budget; value-only calls do not generate proposals.

Per friendly group/cell, Extend proposes 1–3 true outward-reach points, always
reserving a connected hugging point when geometrically available, even inside
maximum reach. It does not invent cell-corner extensions. Join takes four
lens-oriented extremes: the two side tips perpendicular to the supporting-stone
axis plus the two axial extremes, deduplicated; no extra centers. Multiway joins
use four cardinal extremes. Capture uses complete enemy liberties. Random reserves
2–4 free points/cell. There is no Restrict/Breathe scoring, large preliminary
pool, diversity ranking, or padding to a target count. The budget remains soft:
log overflow instead of silently dropping selected geometric opportunities.
Only the direct shortlist receives authoritative legality/tactical/splitting
features. Illegal proposals are removed; adaptive refill is not yet implemented.
After fine scoring, geometry mode keeps the top three legal coordinates per cell
(or fewer if fewer are legal). The within-cell softmax uses only those retained;
cell and pass mass stay the same. Complete-cell inference and complete-cell training
are unchanged, as is final move selection.

`proposal_seconds`, `proposal_preliminary`, and `proposal_overflow` report extra
CPU work separately from fine extraction. With `infer --profile-json`,
`proposal_stages` splits generation into setup, Extend, Join, Capture, Random,
tagging and finishing; source counts are Extend/Join/Hug/Capture/Random and overlap.
`proposal_preliminary` now equals the direct pre-legality shortlist size.
The [old stage breakdown](../history/2026-11-14-geometry-proposal-stages.md) describes
v1, not the current generator. Coverage of rare splitting moves and playing
strength need measurement; coordinate
reduction alone is not evidence of equivalent strength. See the
[geometry proposal policy](geometry-proposals.md).

For enlarged boards using the shared **ContinuGo embedded viewer**, with legal
proposal dots or mover-coloured candidate stones (default layer opacity 0.2):

```sh
OUT="scratch/$(date -u +%Y%m%d-%H%M%S)-geometry-proposals"
cargo run --bin proposal-view -- --model MODEL --ort-library LIBONNXRUNTIME \
  --sgf GAME.sgf --ply 35 --budget 16 --output "$OUT/previews"
```

The new output directory contains `index.html`, a copy of the shared
`continugo-viewer.js` bundle, and `proposals.json`. Open `index.html` directly;
no server or network access is needed. Source filters include **Connected hugging**,
**Extend + Hug**, and **Join — lens extremes**.
Toggle **Dots / Stones**, adjust stone opacity, and show/hide coarse cells.
Opacity is applied to the whole candidate layer so overlapping alternatives remain
translucent. Overlays do not intercept native hover/group/capture previews.

By default the bundle is read from
`../continugo/frontend/viewer/dist/continugo-viewer.js`, relative to this checkout.
Build it in the sibling repository with `mise run //frontend:build-viewer` if
missing, or pass `--viewer-bundle PATH`. The generator copies the built bundle;
it does not edit or build the sibling repository. SGF is embedded safely in the
page; native replay is checked against the authoritative Rust position in browser
tests. Shaded cells are the actual coarse-NN selections; candidates are proposals,
not final fine-NN/MCTS choices. No output directory, source SGF or model is overwritten.

Browser smoke test (Node 22+ and Chrome; Node 20 needs `--experimental-websocket`):

```sh
node tests/test_proposal_view.mjs "$OUT/previews/index.html" "$OUT/screenshots"
```

An optional second argument writes new dots/stones PNG screenshots to that
directory. The test checks both modes, opacity, every source filter, native replay,
hover passthrough, and overlay alignment after resizing/offsetting the board.

### Randomized policy-search caps

The training loop and standalone self-play share
[randomized-budget defaults](constants.md#search-effort-and-action-selection).
For an explicit custom mixture:

```sh
mise run neural-selfplay -- --model scratch/model-001 --simulations 100 \
  --policy-simulations 400 --policy-search-probability 0.25 --output scratch/mixed-budget
```

The expensive budget is the **total**, not additional simulations. A separate
seeded RNG chooses the tier before search. Cheap moves must meet the
[minimum budget](constants.md#search-effort-and-action-selection), preserve their
actual visit counts in SGF, and train only the value/score/ownership heads. Only
expensive moves supply policy supervision. In neural training, a stable winning
side across the last three raw post-move estimates reduces expensive moves' cap
and policy weight, without changing their exploration or temperature settings.
Zero probability disables tiering and keeps ordinary all-policy training.
The same options work for bootstrap MCTS, but not direct random play; evaluation
rejects randomized caps. See [loop budgets](loop.md#randomized-policy-search-budget)
and [SGF masks](features.md#sgf-replay-and-labels).

## Cross-game batching

Neural self-play and new loops share the
[concurrency, batch-limit and collection-wait defaults](constants.md#parallelism-and-memory-limits).
Actual concurrency is capped by the number of games requested; request enough
games to use all configured slots. For example:

```sh
mise run neural-selfplay -- --model scratch/model-001 --games 64 --concurrent-games 64 --inference-batch-size 32 --inference-batch-wait-ms 2 --output scratch/batched-001
```

See the [early concurrency measurements](../history/2026-11-04-concurrency.md)
for parity checks and memory costs. The [cg16 13×13 pilot](../history/2026-12-25-cg16-selfplay-encoder-profile.md)
motivated raising the default to 64 active games while retaining the configured
batch limit of 32 and 2 ms collection wait. These are hardware/model-specific;
override them when appropriate.
Training feature workers are separate and unchanged. Random/unguided self-play
remains sequential. Existing loops restore their frozen configuration.

See [resource defaults and bounds](constants.md#parallelism-and-memory-limits) for these options:

- `--concurrent-games`: capped by games requested.
- `--inference-batch-size`: positive configured cap, default 32. The pipeline also
  caps batches at half the active game slots (rounded up). Larger settings can
  increase memory use; they are not bounded by the default.
- `--inference-batch-wait-ms`: zero drains immediately available
  requests; a single active game never waits to collect a batch. The bound covers
  collection, not queueing/execution latency. Batch-one concurrency is a control
  for overlap without neural batching. Use `--concurrent-games 1` for a sequential
  control. [Loop](loop.md) resumes may retain older saved settings.

Each synchronous tree has one outstanding query. A CPU preparation worker feeds a
single model-owning execution worker through a one-batch bounded channel. Coarse
features for the next batch overlap encoder execution for the preceding batch;
one shared feature pool serves both coarse and exact work. There is no intra-tree
parallelism or virtual loss. Baseline random/unguided engines bypass this scheduler.

To leave requests available to both stages, actual execution batches are capped at
`min(inference_batch_size, ceil(active_game_slots / 2))`. The user setting remains a
maximum, not a required batch size. No pipelining opt-in or alternative scheduler
is retained. See the [pipeline measurements](../history/2026-11-18-inference-pipeline.md).

Cache misses batch by actual resolution without padding. Identical Game snapshots
within a batch share preparation and an encoder execution even with cache disabled.
The preparation worker serves cached values directly. Cache lookups/inserts use a
short shared lock, never held during feature extraction or ONNX calls. Execution
rechecks the cache: speculative preparation can become unnecessary, or a context
seen during preparation can be evicted before execution (then features are
extracted on demand). When every input is already prepared, execution gathers
buffers directly rather than waiting on the shared feature pool; genuine fallback
extraction remains parallel. Cached values return when dequeued; uncached values
return after encoding, before exact policy work. Policies
batch separately with per-position selected cells. Scorer calls stream at most
65,536 coordinates per position and 262,144 aggregate rows, also respecting model
chunk size. If needed, they split the position group to preserve the row budget
without reducing the encoder's batch size.
Ragged coordinate lists are padded only for scorer transport; padded rows receive
no rules analysis and never enter a cell's probability normalizer. The pool parallelizes positions
and rows. Each reply still contains a million logits and legality (~5 MB/position).
Queued replies/search state are bounded by concurrency, not the cache payload cap;
these bounds are not total RSS/VRAM limits.

Game index fixes seed, size, and filename regardless of scheduling; output arrives
in completion order. Existing files are never overwritten. Batch-one concurrency
is checked against sequential SGFs; larger batches have native output parity tests,
but floating-point differences can change trajectories. An inference error fails
requests rather than falling back. Game/output errors stop new assignments, drain
in-flight games, and join workers. Disconnects become errors, not blocked clients.
Per-game restart recovery belongs to [loop](loop.md#interruption-semantics).

## Records and measurements

Neural SGFs carry player/model identities, seed/search settings, and pre-move root
visits; replay/label rules are in [features](features.md#sgf-replay-and-labels).

Stderr reports whole-run moves/s, selective-policy/value calls, coarse/exact feature,
encoder/scorer time, cache statistics, and encoder/scorer batch counts/maxima.
`exact_coordinates` counts real extracted rows (not padding), and `selected_cells`
counts proposed cells. `scorer_batches` counts chunk calls; `scorer_positions`
counts selective policies.
Queue/request seconds sum across clients and can exceed wall time; request seconds
/ requests gives mean latency. Queue time covers collection and waiting between
preparation and execution. These counters are zero without the worker. Coarse
preparation and execution stages overlap, so their elapsed times must not be added
to reconstruct wall time. Coarse profiling counts actual extraction work, including
speculative preparation subsequently made unnecessary by a cache fill.
Per-game concurrent latencies must not be summed as batch wall time.

Compare the same seeds, sizes, and budgets across sequential, concurrent batch-one,
and batched execution; report outcomes/trajectories as well as time. Model load is
outside game time. Memory includes transient full-domain outputs, not a million-
action vector per tree node. Historical results are in [benchmarks](../benchmarks.md).
