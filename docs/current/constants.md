# Constants, defaults and budget formulas

A pipeline-ordered inventory of the current implementation's numerical choices,
including formulas that act like constants even though they have no named constant
in code. **Shared code defaults are the normal tuning surface.** When changing
intended behavior, update the defaults/formulas at the linked source definitions
and update this document, rather than adding campaign-specific overrides.
Campaign overrides are for deliberately exceptional experiments, not the usual
way to tune the system.

Propagation is a separate implementation concern: currently, loop resumes restore
saved settings, campaign forks mostly inherit their parent, and architecture and
optimizer settings come from checkpoints. A shared-default change therefore needs
an explicit adoption step for an existing/forked campaign where inheritance would
otherwise preserve the old value; editing a recipe alone is not a replacement for
changing the shared default. Frozen runtimes do not silently pick up source edits.
See [campaigns](campaigns.md) and [loop](loop.md).

Defaults belong to the layer that owns the choice, not to a cross-language config
file. Python's [`selfplay.py`](../../python/continugo_train/selfplay.py) owns base
search, self-play and inference settings; `LoopConfig` inherits those unchanged, and
`EvaluationConfig` owns match budgets. Direct self-play/arena commands use the
same settings as their training/evaluation workflows. The native workers
**require** these values: they have no competing gameplay/search defaults.
Use `mise run selfplay`, `neural-selfplay`, `arena`, `infer` or `play` for the Python
callers; direct native invocations must supply the required flags. Ordinary rated
komi is Rust-owned: Python omits it unless a comparison explicitly chooses another
value. Callers either omit a Rust-owned option or provide a Python-owned value;
do not duplicate a fallback in both layers. Frozen Python/binary snapshots and
recorded settings retain their existing behavior. See [game contexts](game-contexts.md).
Hard limits, model/optimizer defaults and rules constants remain in their modules.

The tables distinguish **choices** (hyperparameters and heuristics), **contracts**
(feature/label/format semantics), and **limits** (resource or validity bounds).
A choice is not a claim of optimality. Contract changes need compatibility handling,
not just a different CLI default. Source links are authoritative. This inventory
covers production pipeline settings and diagnostic command defaults, not test
fixtures, historical experiments, UI styling or dependency-internal defaults.

- [Boards and self-play](#1-boards-and-self-play-generation)
- [Training/validation game windows](#2-choosing-training-and-validation-games)
- [Position sampling and optimization](#3-position-sampling-and-optimization)
- [Representation and model](#4-representation-and-model-contracts)
- [Inference proposals and resource bounds](#5-native-inference-proposals-and-resource-bounds)
- [Evaluation and ratings](#6-evaluation-champions-and-ratings)
- [Formats, seeds and operational defaults](#7-formats-reproducibility-and-operational-defaults)

## 1. Boards and self-play generation

Sources: [`LoopConfig`](../../python/continugo_train/loop.py),
[native self-play CLI](../../src/main.rs),
[Python allocation](../../python/continugo_train/sampling.py),
[native allocation](../../src/sampling.rs).

| Setting | Current value / rule | Kind |
|---|---|---|
| Supported training board equivalents | Integers 9–19 inclusive | Limit |
| Default sizes | `9,11,13,15,17,19` | Choice |
| `size_weights` / `DEFAULT_SIZE_WEIGHTS` | `9:1,11:1,13:1,15:1,17:1,19:1`: equal weights across six sizes | Choice |
| Weight bounds | Integer 0–1000; zero excludes a size; unspecified sizes have weight 1 | Limit / rule |
| Weighted cycle | Smooth weighted round-robin after GCD reduction; default `[9]`; maximum 4096 entries | Rule / limit |
| `uniform` | Literal supplied size cycle; disables position-quota downsampling | Choice |
| Loop generation order | One size per round, cycling supplied sizes; default 9 → 11 → 13 → 15 → 17 → 19 | Choice |
| Games per loop iteration | `round(150 * 9 / size)`: 150/123/104/90/79/71 for sizes 9/11/13/15/17/19; explicit `games_per_iteration` sets a fixed count; `games_by_size` takes precedence; standalone self-play defaults to 1 game | Choice |
| Engine | Standalone `mcts`; loop explicitly uses `neural` | Choice |
| Game move cap | 1024 plies | Choice |
| Initial seed | 0 | Choice |
| Loop iteration target | 1 for a new loop unless supplied; total target, not additional rounds | Choice |

Round `r` (one-based) uses
`sizes[(r - 1) % len(sizes)]` for every game. For game index `i` (zero-based),
let `o = sum(game_count(k) for k in range(1, r)) + i`;
the game seed is `seed + o`. Counts taper with board side length by default.
Seeds must fit u64; native game counts and simulation counts fit positive u32.

A move cap is a safety cap, **not a scoring rule**: truncated games do not acquire
outcome/score/ownership labels. SGFs are deduplicated by decoded board and plays,
not filename, comments, seed or player name.

### Search effort and action selection

Sources: [Python playing profiles](../../python/continugo_train/selfplay.py),
[search](../../src/search.rs), [self-play](../../src/selfplay.rs),
[optional rollouts](../../src/search/rollout.rs),
[coarse root noise](../../src/inference/root_noise.rs). See [inference](inference.md).

| Setting | Default |
|---|---:|
| Self-play cheap / expensive simulations | 100 / 500, inside or outside the loop |
| `policy_search_probability` | 0.25 |
| Evaluation simulations | 128, evaluator or arena command |
| Bootstrap simulations | 32, fixed; explicitly supplied by bootstrap preparation |
| PUCT coefficient `cpuct` | 1.5 |
| Progressive-widening coefficient / exponent | 3.0 / 0.5 |
| `proposal_attempts` | 128 |
| Independent placement exploration fraction, cheap / expensive self-play | 0.10 / 0.25 |
| Cheap self-play, rated and all other play top / exploratory coarse cells | 32 / 0 |
| Self-play top / exploratory coarse cells, expensive | 32 / 16 |
| Evaluation, human play and diagnostic independent placement exploration fraction | 0.10 |
| Expensive self-play root Dirichlet total concentration | 11; per finite coarse cell `alpha = total / K` |
| Root Dirichlet mixing weight | 0.25 |
| Outcome utility factor `win_loss_utility_factor` | 1.0 |
| Bounded static score factor `static_score_utility_factor` | 0.1 |
| Bounded dynamic score factor `dynamic_score_utility_factor` | 0.3 |
| Dynamic center zero nudge `dynamic_score_center_zero_weight` | 0.2 (20%; capped at dynamic width) |
| Dynamic width `dynamic_score_center_scale` | 0.75 × sqrt(board area); static width fixed at 2 × sqrt(board area) |
| Neural useless-move penalty `useless_move_penalty_points` | 5 board points; 0 disables |
| Bootstrap eye avoidance | Off; unguided MCTS opt-in only |
| Rollout move cap / pass probability | 512 / `1/32` |

These are choices, with the following formulas and constraints:

- Each move independently selects the expensive tier with probability `p`.
  Before visit reductions, expected simulations are `(1-p)*cheap + p*expensive`:
  **200/move** at the defaults. With tiering enabled, only expensive moves train
  policy; cheap moves still train all three critics. `p=0` restores fixed-budget,
  all-policy training; `p=1` selects the expensive tier every move. Enabled
  tiering requires `cheap >= 32` and `expensive >= cheap`; `p` is in `[0,1]`.
- On expensive neural training moves only, use the smallest win estimate `w`
  for the same favored side across the previous three plies (cheap or expensive).
  If `w > 95%`, reduce the cap toward the cheap budget and the policy weight
  toward `0.1`, both by the fraction `((w - 95) / 5)^2`. Round the new visit cap
  half up. Use the rounded raw post-move estimates already written to SGF; no
  extra model query or searched win estimate is needed. Equal budgets are a no-op.
- Allowed placement children at node visit count `N`:
  `ceil(widening * N**widening_exponent)`, default `ceil(3*sqrt(N))`.
  Pass is a separate child, outside this placement quota. The exponent is strictly
  between 0 and 1; at most one placement child is added per simulation.
- Neural PUCT selection: `Q + cpuct * sqrt(N) * prior / (1 + child_visits)`.
  Placement proposals use `q = epsilon*uniform + (1-epsilon)*policy`, with
  `epsilon=0.10` for cheap self-play, evaluation, human play and diagnostics, and
  `0.25` for expensive self-play, with importance weights `policy/q`. Their stratum retains the
  full placement probability; pass retains its own mass. `epsilon` must be in `(0,1]`.
- Coarse root noise applies only to expensive, policy-training neural self-play
  moves while randomized policy-search budgets are enabled. Cheap moves,
  fixed-budget play (`p=0`), bootstrap MCTS and evaluation stay noise-free.
  Draw symmetric Dirichlet noise over all finite coarse placement cells before
  top/exploratory cell selection; mix conditional placement probabilities as
  `(1-weight)*policy + weight*noise`. Use the same mixed weights for cell selection
  and search priors. Pass retains its tempered global mass; noise does not alter
  within-cell scoring. Total concentration is board-size-independent. A query-seeded RNG
  stream keeps noise reproducible independently of batching and cached contexts.
  SGF root metadata records the noise contract and constants. Frozen campaign
  binaries must be explicitly upgraded or forked to use this behavior.
- Root policy temperature (distinct from move-selection temperature) applies only
  to the same expensive neural self-play roots as noise. With `m` individual moves
  already played and square board width `B`, `T = 1.1 + 0.15 * 2**(-m/B)`:
  early **1.25**, late **1.1**, half-life **19** scaled by `B/19`.
  Divide coarse-cell and pass logits by `T` jointly, and fine logits by `T`
  within each cell. Apply coarse temperature before Dirichlet mixing and before
  candidate selection; use those same mixed weights for cell priors. Candidate
  pruning preserves the tempered pass/placement split. This is hierarchical
  tempering, not exact tempering of the full joint action distribution (which
  would require fine normalizers for unselected cells). It never modifies cached
  encoder outputs. Cheap/fixed-budget searches, descendants, bootstrap and rated
  evaluation remain unchanged; visit targets and move-selection schedules are
  not directly transformed. SGF metadata records `root_policy_temperature`.
  Verified against KataGo commit
  [`52df93b`](https://github.com/lightvector/KataGo/tree/52df93bffb4d8937a2abfeafa17a152ba6a5dd01):
  `cpp/configs/training/selfplay1.cfg` sets 1.25/1.1 and half-life 19;
  `cpp/search/searchhelpers.cpp` (`maybeAddPolicyNoiseAndTemp`, `interpolateEarly`)
  tempers the flat policy including pass before noise. KataGo shares its
  move-selection half-life parameter; our root-policy half-life stays fixed at
  19 independently of move-selection overrides.
- Search utility: `1.0*outcome + 0.1*static + 0.3*dynamic`. Independent additive
  factors; static/dynamic are Gaussian expectations of `(2/pi)*atan((p-c)/h)`.
  Widths are 2 and 0.75 times sqrt(board area). Static center is zero; dynamic
  center is the root expected score nudged 20% toward zero, capped at its width,
  shared throughout the search. Convert normalized mean/stdev using `SZ²`.
  See [utility details](auxiliary.md#search-utility). Observed terminal jigo is a
  loss for both sides: outcome `-1`, score `0`; backup retains a shared penalty
  equal to `win_loss_utility_factor` rather than turning it into a win by negation.
- Self-play samples moves proportional to `visits**(1/T)`. Cheap/fixed-budget
  defaults are `chosen_move_temperature_early=0.50`, `chosen_move_temperature=0.10`,
  `chosen_move_temperature_halflife=19`. Expensive defaults are `0.75`, `0.15`, `19`.
  For square board width `B` and `m` individual moves already played,
  `T = late + (early-late)*2**(-m*19/(halflife*B))`.
  All three settings are configurable through matching kebab-case CLI flags in
  both the generator and training loop; `--policy-chosen-move-temperature-early`,
  `--policy-chosen-move-temperature` and `--policy-chosen-move-temperature-halflife`
  independently configure expensive searches. Temperatures must be finite and nonnegative;
  half-life must be finite and positive. `T=0` selects maximum visits; setting both
  temperatures to 1 restores legacy sampling. Older resumed loops retain `T=1`.
  The schedule changes played moves, not policy-training visit targets.
  Evaluation still takes maximum visits, randomly breaking ties. Winning passes
  are not forced.
- Cell budgets are runtime search settings, not network/bundle metadata. Cheap
  self-play, rated and all other play default to 32 + 0; expensive self-play to 32 + 16.
  Self-play overrides apply per query, at roots and descendants:
  `--top-cells` / `--exploration-cells` for cheap/fixed-budget play,
  `--policy-top-cells` / `--policy-exploration-cells` for expensive play.
  `--policy-independent-exploration` separately controls the expensive proposal
  mixture. Cell selection and within-domain coordinate sampling are distinct;
  reducing the latter cannot recover omitted cells. Top counts must be positive;
  exploratory counts may be zero. Evaluation uses the runtime 32 + 0 budget.
  These self-play settings are heuristic starting choices, adopted without benchmarks.
  Existing frozen campaigns (including cg14) retain their binaries and artifacts.
  Current inference ignores historical cell budgets in bundle metadata; new checkpoints
  and exports no longer contain them.
- Rollouts average naturally completed evidence only. Unfinished playouts are
  unknown, not draws; no completed evidence yields no value observation.

## 2. Choosing training and validation games

Sources: [window selection and `LoopConfig`](../../python/continugo_train/loop.py),
[split assignment](../../python/continugo_train/data.py). These formulas are
**policy choices**, not consequences of the rules or network architecture.
See [window semantics](loop.md#training-and-validation-windows).

### KataGo position window (the default)

This is the only window policy, using `d` after the current self-play round:

```text
W = min(d, 250_000 + (0.4 * 250_000**0.35 / 0.65)
        * (max(d, 250_000)**0.65 - 250_000**0.65))
window_target = ceil(W)
```

| `d`: lineage positions | Combined window target (positions) | Fraction of `d` |
|---:|---:|---:|
| 100,000 | 100,000 | 100% |
| 250,000 | 250,000 | 100% |
| 1,000,000 | 474,968 | 47.50% |
| 10,000,000 | 1,788,253 | 17.88% |
| 100,000,000 | 7,654,481 | 7.65% |
| 1,000,000,000 | 33,857,958 | 3.39% |

`d` includes all generated lineage positions, including validation and truncated
games; repeated training exposures do not increase it. Up to 250,000 positions,
keep all available eligible positions.

Select whole games toward the **combined** target first, independent of split
labels, then assign train/validation within that window (`validation_fraction=0.02`).
Per-size position budgets are proportional to board side length times configured
size weight, capped by availability; unused capacity is redistributed in the same
proportions. Selection is newest-round-first within each size, with canonical
duplicates removed. All local rounds and explicit bootstrap games are candidates;
there are no additional game-count or iteration-count caps. Budget rounding and
the final whole game per size may overshoot. This changes retention, not training
sampling weights; frozen runtimes/windows keep their original selection.
Permanent holdout pins survive window changes and forks. Only selected unseen
identities get new pins. Do not pull separate validation games from outside the
window or reassign held-out games to make a split nonempty; fail if either split
has no usable game. Selection, budgets and assignments are frozen per round.

### Assigning permanent holdouts

Split assignment is stratified by raster resolution. For a bucket of `n` unique
games, the desired validation count is:

```text
H = max(1, min(n-1, round(n*v)))    if n > 1
H = 0                             if n = 1
new_validation = max(0, min(unseen_games, H - already_held_out))
```

`round` is Python's ties-to-even rounding, unlike the windows' `ceil`.
Game-ID-sorted buckets are shuffled with `Random(seed)`; unseen identities fill
only the missing holdouts. Existing assignments are never undone, so the final
fraction need not equal `v` exactly (or have precisely `H` holdouts).

## 3. Position sampling and optimization

Sources: [training `Options` and CLI](../../python/continugo_train/train.py),
[data loader](../../python/continugo_train/data.py),
[position quotas](../../python/continugo_train/sampling.py),
[augmentation](../../python/continugo_train/augmentation.py),
[losses](../../python/continugo_train/losses.py).

### How much of the selected corpus is used

| Setting | Standalone fresh training | Loop |
|---|---|---|
| Epochs per job | 3; resume without `--epochs` adds one to completed epochs | 1 |
| `steps_per_epoch` | 0 = exhaust stream | 0 = exhaust stream |
| `positions_per_game` | 0 = all eligible pre-move positions | 0 = all eligible pre-move positions |
| `positions_per_epoch` | 0 = entire eligible stream | 65,536 globally sampled training positions; 0 disables |
| `validation_positions_per_game` | 0 = all eligible positions | 0 = all eligible positions |
| `batch_size` | 64 | 64 |
| Feature workers | 6; 0 = serial | 6 |
| Shuffle buffer | 8 samples; 0 = off | 8 |
| Feature-cache mode | `require` | `require` |
| D4 augmentation | `d4`: uniform draw among 8 symmetries during training only | Inherited from parent |
| Training device / Torch threads | `auto` / `min(4, cpu_count or 1)` | `cuda` / 4 |

The loop defaults to one epoch of up to 65,536 training positions, uniformly
sampled without replacement from its selected window before feature loading.
The seeded sample refreshes each epoch/iteration. Smaller pools are exhausted.
At batch 64 this is 1,024 optimizer steps when the pool is large enough.
Validation remains exhaustive and is not subject to this budget. Standalone
initial training remains uncapped; use `--positions-per-epoch 0` explicitly when
starting a fresh job from a previously capped checkpoint. Explicit per-game and
step caps can further restrict the sampled stream.
Policy sample count can be smaller than total samples because of the cheap-move
policy mask.

Training shuffles games/plies each epoch. Capped validation plies are a stable
seeded random subset, sorted in ply order; validation is not D4-augmented.
Batches contain one spatial resolution and keep final partial batches. Weighted
plans already shuffle within sizes and disable the global shuffle buffer.

For positive-weight sizes with available position counts `a_s`, weights `w_s`,
`W = sum(w_s)` and `k` available sizes, the weighted position budget is:

```text
B = min(sum(a_s), max(k, floor(min_s(a_s * W / w_s))))
```

Distribute `B` references by the weighted cycle, skipping exhausted sizes, without
replacement. This **downsamples** surplus positions rather than upweighting their
loss or oversampling scarce sizes. Absent sizes renormalize; tiny pools may not
achieve exact proportions. The quotas apply independently to train and validation,
after per-game caps. `uniform` bypasses this quota reduction.

### Optimizer and objective

| Choice | Fresh-training default / rule |
|---|---|
| Optimizer | FP32 SGD with momentum; no learning-rate schedule |
| Learning rate | `0.0003` (continuations inherit the parent checkpoint unless explicitly overridden) |
| Momentum | `0.9` |
| Weight decay | `1e-4` |
| Gradient-norm clip | `5.0`; 0 disables clipping |
| Policy CE / outcome MSE coefficients | 1 / 1 |
| Final-score Gaussian NLL coefficient | `score_loss_weight=0.5` |
| Ownership MSE coefficient | `ownership_loss_weight=0.5` |
| Ownership pixel weights | Control-volume area / 1,000,000; sum to 1, not uniform pixel counts |
| Outcome targets | Win `+1`; loss **or jigo** `-1` (`jigo-loss-v1`) |
| Schema-7 final-score target | Side-to-move `(black_area-white_area)/1,000,000 - komi/SZ²`; no net-score clipping |
| Ownership targets | Side-to-move signed area fraction per control volume, in `[-1,1]` |
| Policy target | Actual root visits divided by their sum; cheap positions have policy weight 0 |

The default objective is `policy_CE + outcome_MSE + 0.5*score_NLL + 0.5*ownership_MSE`.
Gaussian score NLL trains both mean and standard deviation; it omits its constant
and may be negative.
Policy CE uses a weighted mean with `policy_weight` in `[0, 1]`; critics average all samples.
These are **training-loss multipliers**, distinct from search utility factors `1.0/0.1/0.3`.
Per the user's instruction, cg9 remains unchanged at `score_loss_weight=1.0` and
`ownership_loss_weight=0.25`. For identical errors, its score-loss contribution is
twice the new default and its ownership-loss contribution is half the new default.
Coefficients do not rescale labels or specify fractions of the total gradient;
loss magnitudes and shared-trunk gradients also matter.
Training uses full coarse normalization and complete target-bearing cells, not a
candidate-only softmax. Score/ownership targets come from the final completed game.

Loop warm-start defaults to **`keep`** optimizer state; standalone warm-start
defaults to **`reset`**. The loop inherits architecture, density, optimizer/loss
settings, augmentation and clipping; `lr=None` means inherit, not zero learning
rate. Local epoch/step counters restart; cumulative lineage progress persists.
The loop exports the latest completed epoch, not the loss-selected `best.pt`.

## 4. Representation and model contracts

Sources: [features](../../src/features.rs), [spatial raster](../../src/features/spatial.rs),
[cells](../../src/cells.rs), [targets](../../src/targets.rs),
[model and `NetworkConfig`](../../python/continugo_train/model.py).
See [features](features.md), [network](network.md) and [auxiliary targets](auxiliary.md).

### Coordinates and inputs

| Contract / setting | Value / formula |
|---|---|
| Coordinate range | `COORD_RANGE=1000`; integer coordinates 0–999 |
| Action IDs | `x + 1000*y`; `COORDINATE_ACTIONS=1,000,000`; pass ID `1,000,000` |
| Board area | `BOARD_AREA=1,000,000` coordinate-area units |
| Current / supported legacy feature schema | `SCHEMA_VERSION=8` / schemas 4–7 (`POINT_SAMPLED_SCHEMA=4`) |
| Coarse planes / exact columns | Schemas 7–8: 17 / 9; schema 6: 14 / 9; schema 5: 12 / 11; schema 4: 12 / 10; names/order are part of the contract |
| Schema-7/8 globals | Raster width / 100; signed side-to-move komi / `SZ²` |
| New self-play komi | Mean 7, Gaussian σ=2, half-point rounding, clipped [0,14]; `--komi-stddev 0` fixes it |
| New arena/rated komi | Fixed 7; SGF root `KM`; missing `KM` means legacy 0 |
| Schema-7/8 net score | `raw_territory_fraction - komi/SZ²`, flipped for White |
| Policy / target version | V8: `centered-cells-v1`; V4–7: `cells-v1`. V7–8: `final-area-komi-v2`; V4–6: `final-area-v1` |
| `samples_per_diameter` | 4 by default; positive integer |
| Raster side length `R` | V8: `SZ*density`; V4–7: `ceil(999*density/stone_diameter)+1`; maximum 2048 |
| Default 9/13/19 diameters and resolutions | Diameters 110/76/52; V8 `R=36/52/76`, V4–7 `R=38/54/78` |
| One-axis cell owner for coordinate `x` | V8: `x*R//1000`; V4–7: `(x*(R-1)+499)//999`; cell ID `cx + R*cy` |
| Count transform | `ln(1+count)/ln(1+1,000,000)`, without clipping |
| Border transform | Distance from permitted stone-center boundary / diameter, clipped to `[0,4]`, then divided by 4 |
| Group bridge radius | `0.40 * stone_radius` (representation only, not game geometry) |
| Group/footprint antialias samples per pixel axis | `min(8, max(1, 1024//R))`; normally 8×8 |
| Physical occupancy / liberty-center coverage | Analytic disc coverage / exact integer-center cell coverage; not the 8×8 approximation |
| Friendly-region splitting | Binary; at least 2 remaining nonempty components; exact 8-neighbour integer connectivity |
| Legacy scalar liberty-area integration | Midpoint slices with `ceil(32/radius)` slices/unit, minimum 1; normalized by `pi*radius²` |
| Schema-6 scalar liberty-area precision | Eight times the legacy midpoint spacing; clipped last slice at its own midpoint/height; analytic empty/single-span shortcuts preserved; no per-group cache |

Rounded raster sample locations have endpoints 0 and 999; control-volume outer
edges are 0 and 1000. Features are side-to-move relative, float32; raster geometry
uses float64. Legality is u8 on the wire / bool in Torch; action IDs are u32 on
the wire / int64 in Torch. The complete feature-name lists, including legacy
inputs, are in [features.md](features.md), not duplicated here.

### Architecture choices for a new model

| `NetworkConfig` field | Default |
|---|---:|
| `channels` / residual `blocks` | 64 / 8 (R1 full-resolution) |
| `half_channels` | 96 (R2–R8 at half resolution); 0 disables the split |
| `gpool_every` / `gpool_channels` | 3 / 16; blocks 3 and 6; interval 0 disables |
| `policy_hidden` | 16 |
| `value_hidden` (shared outcome/score) | 64 |
| `value_channels` (shared spatial value/ownership) | 32 |
| Exact scorer `chunk_size` | 65,536 coordinates |
| `value_activation` | `leaky_relu`, slope 0.1; `relu` is supported |

Fresh models use pre-activation residual blocks (`residual_activation="pre"`):
BN/ReLU/Conv → BN/ReLU/Conv → shortcut addition, with no post-add activation.
The stem is a bare convolution; final BN/ReLU after additive fusion precedes the
heads. Each resolution has its own scalar projection, shared by its blocks and
added after the first BN, before ReLU, in every residual branch
(`global_conditioning="residual"`), leaving shortcut paths untouched. Older
checkpoints retain their saved layout and conditioning behavior.
The trunk and each residual convolution use 3×3 kernels, padding 1, no convolution
bias. Every third residual block adds a parallel 3×3 global branch from the first
BN/ReLU output, with BatchNorm/ReLU, mean/max pooling, and a linear projection
broadcast into the first local convolution's output after its BN, before ReLU. Spatial policy/ownership
projections use 1×1 kernels.
Shared value spatial features use leaky-ReLU slope 0.1; outcome and ownership
end in tanh. Score mean is linear; standard deviation is softplus + 0.001,
positive with no upper cap (`shared-gaussian-linear-v2`).
Score training uses Gaussian NLL. Search integrates bounded static/dynamic
arctan score utilities over predicted uncertainty. Fine policy uses ReLU and bilinear sampling with
`align_corners=True`, mapping coordinates by `2*x/999-1`. These architecture
choices are checkpoint-pinned, not replaced when defaults change.

## 5. Native inference proposals and resource bounds

Sources: [geometry proposals](../../src/geometry_proposals.rs),
[inference](../../src/inference.rs), [batch scoring](../../src/inference/batch.rs),
[batch worker](../../src/inference/batching.rs),
[parallel games](../../src/selfplay/parallel.rs),
[splitting cache](../../src/features/splitting.rs).

### Candidate-domain choices

| Choice / contract | Current value |
|---|---|
| Schema-5 through schema-8 default proposal contract | `geometry-v2-frontier` |
| Legacy schema-4 / reference mode | `complete-cells-v1`; `infer --complete-cells` opts in |
| Geometry `DEFAULT_BUDGET` | 16 per selected cell, **soft**, not a hard candidate cap |
| `infer --geometry-budget` range | 1–128 |
| Extend quota | At most 3 points per originating friendly group per selected cell; includes reserved connected hugging |
| Join proposals | Up to 4 lens extremes per overlap region; 4 cardinal extremes for multiway regions |
| Capture proposals | Up to 4 cardinal extremes per connected capture patch per selected cell |
| Random reservation | `slots = min(free_coordinates, clamp(budget//4, 2, 4))`; up to `4*slots` sampling attempts |
| Source bits | Extend 1, Join 2, Hug 4, Capture 16, Random (`COVERAGE`) 32; Hug also carries Extend |

Top-cell selection uses runtime top-ranked and distinct exploratory cell
budgets listed above, capped by grid availability. Geometry operates only in their union;
multiple groups/regions can overflow the soft budget. Only the shortlist gets
exact move features. Full coarse pass mass is preserved; placement mass is
redistributed over selected nonempty cells, with a local legal softmax. With no
selected legal placement, pass probability is 1. See [proposal details](geometry-proposals.md).

### Parallelism and memory limits

| Setting / bound | Current value |
|---|---|
| Concurrent neural games | 64 default; positive; active slots capped by game count, with one OS thread per active slot |
| Non-neural concurrency | 1 |
| Inference batch size | 32 default; positive; pipeline caps at half the active game slots (rounded up); homogeneous resolution |
| Collection wait | 2 ms default; valid 0–1000 ms; forced to zero with one active game; partial batches still run |
| Worker request-queue capacity | Supplied from active game concurrency |
| ONNX intra-op / inter-op threads | 1 default / fixed 1; thread spinning off |
| Exact feature pool | 6 threads default; 1 = serial |
| Parallel exact extraction chunk | 4096 coordinates |
| Native scorer width for batch size `b` | `min(model.chunk_size, 65,536, floor(262,144/b))` |
| Encoded-context LRU | Byte-limited only, no entry cap; `--cache-bytes` defaults to 5 GiB (`5368709120` bytes), 0 disables; subject to shared retention budget |
| Shared retention budget | `CONTINUGO_RETAINED_MEMORY_BYTES` defaults to 5 GiB (`5368709120` bytes); covers cached encoder payloads and pooled backing buffers |
| Idle buffer pool cap | `CONTINUGO_BUFFER_POOL_BYTES` defaults to 5 GiB (`5368709120` bytes), 0 disables reuse; subject to shared retention budget |
| Captured-survivor splitting-index cache | 16 states and 4 MiB accounted index/key payload per extractor |
| Loader sample queues | One queued sample per worker; active workers `min(workers, plans)` |
| CUDA device / arena limit | Device 0 / 2 GiB ONNX allocator limit |
| CUDA convolution options | TF32 off; heuristic algorithm search; max-workspace option off |

Context-cache accounting includes encoded tensors and optional proposal geometry,
not Game keys or allocator overhead. Splitting-cache accounting excludes the
parent index and thread-local scratch. Oversized entries are computed without
retention. The ONNX arena limit is not a whole-process/GPU memory cap. Native
commands and the loop default to CUDA; requesting CUDA never silently falls back
to CPU.

## 6. Evaluation, champions and ratings

Sources: [shared champion policy](../../python/continugo_train/rate_saved.py),
[evaluation config](../../python/continugo_train/evaluation.py),
[paired-color planning](../../python/continugo_train/gate.py),
[arena CLI](../../src/bin/arena.rs). See [evaluation](evaluation.md).

Training and experimental actors do not depend on these results. Champion changes
are automatic evaluation decisions; **accepted publication still requires explicit
user approval**, with no numerical auto-publication threshold.

| Choice | Current value / rule |
|---|---|
| Loop model-saving cadence | Every round; 0 disables; independent of rating cadence |
| Shared evaluator eligibility / challenge cadence | Every fifth round; every eligible round challenges |
| Initial evaluation champion | Random bot, `random-no-eye-fill-v1` |
| Promotion challenge | 100 games at 9×9 against the reigning champion; at least 70 **wins** to promote |
| Post-promotion anchor | 100 fresh games at each of 9×9, 13×13 and 19×19 against the defeated champion |
| Additional 9×9 history | 100 rated games each against the defeated champion’s two immediate predecessors, if available; no substitutes. |
| Evaluation simulations | 128, shared by the evaluator and arena launcher; native arena requires a budget |
| Shared evaluator neural / random move cap | 1024 / 1024 for new evaluators; existing evaluators retain frozen values |
| Generic `EvaluationConfig` match / random defaults | 20 / 10 games; both move caps 1024 |
| Native arena | Requires game/search/inference settings; seed 0 and start index 0 remain native defaults |
| Shared evaluator initial seed / family | 97,000,000 / `cg5` |

Draws/truncations are not wins for champion thresholds. Match scores count a draw
as 0.5 and exclude unresolved games; conservative score bounds count unresolved
points as 0 at the lower bound and 1 at the upper bound.

For global match ordinal `o`, size is `cycle[(o//2) % len(cycle)]`, seed is
`base_seed + o//2`, and the candidate is Black iff `o` is even. Thus each pair
shares size/seed and swaps colors. Evaluation game counts must be even; allocating
a batch of `n` games advances the shared seed cursor by `n//2`.

### Rating scales and optional matchmaking

Sources: [rating state](../../python/continugo_train/ratings.py),
[joint fit](../../python/continugo_train/joint_ratings.py),
[adaptive scheduler](../../python/continugo_train/adaptive_ratings.py),
[round-robin](../../python/continugo_train/round_robin.py).

The shared artifact store rebuilds ratings with the joint Bradley–Terry fit
(`joint-bt-v2`). Older/incremental rating jobs use static Glicko; the initialization
and adaptive-information rules below also cover those paths.

| Choice / formula | Value |
|---|---|
| Random anchor | Rating 100, deviation 0 |
| Initial neural deviation | 350; incremental state starts from parent rating when available, otherwise 100 |
| Elo/Glicko log-odds scale | `Q = ln(10)/400` |
| Joint Bradley–Terry smoothing | Half a win + half a loss for each observed opponent pair |
| Disconnected joint-fit component prior | Mean rating `N(100, 350²)`; no relative-strength shrinkage |
| Joint-fit solver limits | 100 Newton steps; gradient max-abs `<1e-11`; Armijo factor `1e-4`; backtracking ×0.5; fail below `1e-12` |
| Adaptive targets / opponent pool | Latest 3 networks / all registered neural networks by default |
| Adaptive completion evidence | Anchored, RD ≤75, ≥20 completed color pairs, ≥2 opponents with ≥4 pairs each |
| Adaptive batch / hard game cap | 4 / 360 attempted additional games |
| Adaptive seed | 9,300,000 |
| Adaptive diversity discount | ×0.01 for already-covered opponents while target diversity is unmet |
| Adaptive completion discount | `(completed_games+2)/(attempted_games+2)` |
| Round-robin defaults | Latest 4 networks, 20 games per matchup, seed 9,100,000 |

Adaptive expected information per game is `(Q*g)²*p*(1-p)`, where
`g=1/sqrt(1+3*(Q*opponent_RD/pi)²)` and
`p=logistic(Q*g*(rating-opponent_rating))`. For target variance `v`, batch size `b`
and information `I`, predicted reduction is `v-v/(1+b*v*I)`. Match scoring sums
reductions normalized by `target_RD²`, with the discounts above. These are
scheduling heuristics, not extra outcome evidence.

## 7. Formats, reproducibility and operational defaults

### Durable formats and caches

Sources: [wire encoder](../../src/feature_io.rs),
[wire decoder](../../python/continugo_train/features.py),
[feature caches](../../python/continugo_train/feature_cache.py),
[cache-generation CLI](../../src/feature_cache.rs),
[export](../../python/continugo_train/export.py),
[runtime](../../python/continugo_train/runtime.py).

| Contract / setting | Value |
|---|---|
| Loop control version | 6; not a game-record format |
| Outcome semantics tag | `jigo-loss-v1` |
| Feature packet magic / header | `CGFEAT02`; little-endian `<8s11If2If`, 68 bytes |
| Feature-cache magic / version | `CGCACHE1` / format 1 |
| Cache prefix | Little-endian `<8sQ32s`, 48 bytes |
| Cache compression | Independent zlib packets, level 3 |
| Maximum cache index / uncompressed packet | 32 MiB / 1,000,000,000 bytes |
| Cache build synchronization / extractor-hash LRU | 64 striped locks / 16 entries |
| Cache modes | `require` (default, including low-level loaders), `auto`, `off`, `prefer` |
| Cache CLI density / build workers | 4 / 4; generation writes caches by default unless opted out |
| ONNX export | Opset 17; metadata key `continugo`; encoder + policy graphs |
| Export verification threads / seed | CPU, intra/inter-op 1 / 1; seed 0 |
| Export parity relative tolerance | `1e-4` |
| Export parity absolute tolerances | Spatial tensors `5e-4`; logits `1e-4`; critics/probabilities `1e-5` |
| Export verification `(batch, resolution, coordinates)` | `(1,38,7)`, `(1,54,73)`, `(2,78,19)` |
| Isolated CUDA runtime pins | ONNX Runtime GPU `1.20.1`; cuDNN `8.9.6.50`; CUDA 11.8 wheel channel |

Caches additionally pin feature names, target version, density, extractor SHA-256
and SGF SHA-256. Matching a schema number alone is not enough. SHA-256 identities
are 64 lowercase hexadecimal characters. There is no default model store: new
standalone loops and rating commands require `--model-store PATH`; campaigns and
resumed loops use their recorded lineage store;
training/loop outputs default under `runs/`, experiments under `scratch/` (see
[artifact paths](artifacts.md)). Native standalone self-play defaults to stdout
(`--output -`). Saved model snapshots default to every round, including later
backfills with `save-models`; `--every N` explicitly selects a sparser cadence.

### Seed derivations (implementation choices)

Sources: [loader](../../python/continugo_train/data.py),
[self-play](../../src/selfplay.rs),
[cell selection](../../src/inference/proposals.rs),
[geometry](../../src/geometry_proposals.rs).

| Purpose | Seed / mixing rule |
|---|---|
| Loop training job, round `r` | `loop_seed + r - 1` |
| Training position plans, epoch `e` | `seed + e*1,000,003`; validation uses `seed` |
| Validation capped plies for one game | `seed XOR int(game_id[:16],16)` |
| Validation size-quota subset | `seed + size*100,003` |
| Training weighted-cycle starting index | `(seed+e) % cycle_length`; validation starts at 0 |
| Shuffle-buffer RNG | `seed + e*1,000,033` |
| Separate D4 RNG | `seed + e*1,000,037 + 17,041` |
| Separate policy-budget RNG | `game_seed XOR 0x706f6c6963796361` |
| Per-cell geometry random RNG | `query_seed XOR wrapping_u64(cell*0x9e3779b97f4a7c15)` |
| Exploratory-cell ordering | First 8 SHA-256 bytes of diameter/query seed/relative stones, then SplitMix-style hashing of seed XOR cell |

The cell mixer uses multipliers `0xbf58476d1ce4e5b9`, `0x94d049bb133111eb` and
right shifts 30, 27, 31. Separate RNGs keep augmentation and expensive-search
sampling independent of loader ordering/search consumption. These choices support
repeatability but do not promise bitwise GPU reproducibility.

### Diagnostics and cleanup

Sources: [synthetic benchmark](../../python/continugo_train/benchmark.py),
[pipeline profiler](../../python/continugo_train/pipeline_profile.py),
[infer CLI](../../src/bin/infer.rs),
[diagnose](../../python/continugo_train/diagnose.py),
[memory sampler](../../python/continugo_train/memory.py),
[feature client](../../python/continugo_train/features.py),
[supervisor](../../python/continugo_train/loop.py).

| Tool / purpose | Defaults / limits |
|---|---|
| Synthetic model benchmark | Diameters 110/76/52; batches 1/4; density 4; 2 warmups, 5 measured iterations; `auto` device; threads `min(6, cpu_count or 1)` |
| Real pipeline profiler | Sizes 9/13/19; CPU; 3 iterations; 1 warmup training step, 12 measured steps; 12 positions/game; 8 search simulations; 1024 moves; seed 800 |
| Profiler parallelism | 64 active game slots (capped by games requested), inference batch 32, wait 2 ms; 6 feature threads, 6 loader workers; training batch 64; Torch threads 1 |
| Native `infer` | Ply 0; seed 0; 0 warmups, 1 measured iteration; default probes `0,999,1000,999999,500500,500501,1000000` |
| Offline `diagnose` | CPU; at most 32 games; threads 1 |
| Neural HTML viewer | Threads 1; rated rendering contract `rated-own-actor-v2` |
| Driver GPU-memory sampler | Poll every 0.1 s; `nvidia-smi` timeout 2 s; sampled high-water mark, not exact peak |
| Explicit timing-chart watcher | Poll every 30 s; refresh on state/journal changes; exit with supplied supervisor PID |
| Loader queue stop polling | 0.1 s |
| Feature subprocess cleanup | Wait 10 s on normal close; 2 s after unexpected stdout EOF; then kill if still running |
| Supervisor interrupted-child escalation | SIGINT: wait 20 s; SIGTERM: wait 5 s; then SIGKILL and wait |

Benchmark/profiler settings are diagnostic workloads, not training recommendations
or implicit overrides of a campaign recipe. Historical campaign-specific numbers
belong in [history](../history/), not in these default tables.
