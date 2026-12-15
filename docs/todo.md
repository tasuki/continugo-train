# ContinuGo AI — Open work

This is a living document.
Remove tasks when implemented.
Prioritize playing strength per wall-clock hour, not profiling for its own sake.

[kg-selection]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L702-L754
[kg-ending]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchhelpers.cpp#L311-L435

## Training efficiency experiments

- [ ] **Endgame safeguards against pointless filling and suicides:** Study
  KataGo's `rootEndingBonusPoints`. Its small ending bonus discourages territory
  filling with capture, connection, ko and rules-dependent exceptions. Our
  ownership-based penalty already has the same 95% activation threshold, but
  misses the fatal points with ownership estimates below that threshold:
  increasing its maximum does not fix that. Compare a strong geometric
  own-eye-fill preference and suitable safety checks; do not conflate filling
  an own eye with capturing dead opposing stones for cleanup. We have not
  demonstrated a useful own-eye-fill sacrifice in these cases. A
  terminal-winning-pass override is a separate, explicit objective decision,
  not a general tactical fix. [Endgame implementation][kg-ending]

- [ ] **Measure the need for repeated-pass endgame pruning:** KataGo's
  `rootPruneUselessMoves` restricts root moves in either player's pass-alive area
  after four opponent passes, targeting prolonged territory filling/suicides.
  First measure residual wasted continuation under our
  existing safeguards; KataGo reports practical savings but we have not found
  a numerical ablation. If warranted, test root-only, four-opponent-pass-gated
  pass-alive safe-area analysis and pruning, including wall-clock savings,
  policy-target effects and tactical regressions. [Implementation][kg-ending];
  [KataGo discussion](https://github.com/lightvector/KataGo/pull/1042#issuecomment-2784792922).

- [ ] **Value-responsive candidate admission and exploration efficiency:** Study
  how KataGo lets the highest-prior unexpanded legal move compete against existing
  children using PUCT/FPU; contrast with our visit-driven progressive widening
  and mandatory first evaluations from a fixed IID coordinate queue (31 draws at
  100 simulations, 68 at 500, under widening 3). Drawing the same samples upfront
  or incrementally does not change exploration; a longer unused queue tail does
  not improve coverage. Investigate admission that responds to explored move
  values, and additional candidate coverage only if measurements justify its
  cost. Verified legal capture witnesses are a separate proposed continuous-Go
  adaptation, not a KataGo feature or proof that a capture is good. Measure
  omission, admission delay, revisits after discovering refutations, and playing
  strength per wall-clock hour. Do not blindly enumerate a million coordinates
  or assume replenishment helps. [KataGo action selection][kg-selection].

- [ ] **Investigate policy-target contamination by mandatory exploration:** Neural
  progressive widening gives every newly admitted coordinate one mandatory visit;
  `3*sqrt(N)` admits about 68 placements at 500 playouts, roughly 13.6% of the
  budget, not necessarily that much erroneous target mass. Measure policy-target
  mass on single-visit moves and otherwise uncompetitive exploration, restricted
  to policy-eligible positions and split by search budget, board size, game phase
  and admission time. Record root Q, priors and selection scores to distinguish
  rejected candidates from late arrivals with insufficient opportunity for a
  revisit; visit counts alone do not establish contamination. Study and cite a
  pinned KataGo policy-target pruning implementation, then propose an adaptation
  accounting for progressive admission if measurements warrant it. Do not blindly
  subtract one visit from every move or automatically discard singletons. Preserve
  original counts for search and move selection; any pruning must produce separate
  training targets. Compare target-only pruning against baseline on matched budgets,
  held-out learning and paired playing strength per wall-clock hour. Coordinate
  with the policy-surprise experiment below, since exploration can inflate surprise.

- [ ] **Test KataGo-style policy surprise weighting before larger architecture
  experiments:** Investigate whether reallocating training exposure improves
  playing strength per wall-clock hour; do not assume high surprise means a
  better target. Study and cite a pinned KataGo implementation, including its
  reference prior, target processing, normalization and cheap-search handling.
  Start with KL divergence from the MCTS policy target to the actor's clean
  neural policy, aggregated over coarse cells plus pass. Distinguish raw,
  temperature-adjusted, Dirichlet-mixed and candidate-renormalized priors;
  measure how noise, mandatory exploration, cell selection and progressive
  widening inflate surprise. Coarse aggregation reduces within-cell candidate
  artifacts but misses within-cell corrections and does not remove cell-selection
  bias. Compare a half-baseline / half-surprise-proportional allocation against
  baseline sampling, preserving existing base weights and policy eligibility
  (cheap-search positions still train critics, not policy, under randomized
  budgets). Specify normalization scope and a zero-surprise fallback. Explicitly
  distinguish resampling from loss weighting and decide how value, score and
  ownership losses are affected; avoid accidental double weighting or unintended
  changes in critic exposure. Keep total training weight, processed positions,
  optimizer steps and self-play search budgets matched; report wall time and
  overhead as well. Compare held-out learning curves and paired playing-strength
  evaluations, preferably across multiple seeds. Retain only measured gains.

## Architecture experiments

- [ ] **Test a multiresolution trunk:** Keep a high-resolution path for precise
  local geometry, alongside a cheaper half-resolution context branch for broader
  spatial reasoning; upsample and fuse context back before the heads. Compare
  against the single-resolution baseline on matched training budgets, held-out
  losses, inference/self-play throughput, memory and playing strength per
  wall-clock hour. Check narrow gaps/stone boundaries and multiple raster sizes
  and sampling densities. Half-resolution convolutions cost roughly 75% less
  only at unchanged channel counts; include downsampling, fusion and channel
  widths in the actual compute budget. Treat this as an experiment, not a
  default change without evidence.

## Later, only for a measured bottleneck

- [ ] **Attribute self-play encoder and coarse-feature costs before further optimization:**
  Separate GPU trunk/coarse-head compute, host/device transfers and synchronization,
  output validation/copying, context-cache handling, and batching/pipeline stalls;
  the current encoder timer includes all of these, not just GPU compute. Profile
  coarse liberty-footprint rasterization, group-canvas reduction and liberty-area
  calculations, plus currently unattributed search/rules/cloning work. Use short
  9x9 trials first, then verify relevant larger boards; keep models, seeds, search
  budgets and concurrency fixed. Stage/thread timings overlap: do not sum them
  into wall-time percentages. Prioritize measured end-to-end gains rather than
  removing the cheap fine-policy scorer. Revisit parent-to-child reuse of dirty
  blocker rows/group geometry only if current profiles justify it, using full
  extraction as a bitwise oracle and bounded immutable/copy-on-write states.
  Consult the [old parent/child audit](history/2026-11-08-parent-child-features.md):
  its workload and removed footprint feature do not establish current benefits.
  The recent short 9x9 large-cache trial improved throughput by about 13% versus
  no cache; avoid assuming the same benefit across full games and board sizes.
  Evidence: `scratch/20261209-byte-cache/REPORT.md`.

- [ ] **Self-play batching:** Revisit only if self-play throughput is a priority
  bottleneck; spare VRAM alone is not evidence that larger batches will help.
  Measure batch occupancy, queue waits, active games/tail effects, CPU rules/feature
  preparation, GPU utilization and inference/transfer time. Sweep concurrent games
  and batch limits separately on fixed models/search settings and board sizes.
  Keep only measured end-to-end gains and check trajectories. See the
  [historical cg13 costs](current/profiling.md#historical-cg13-self-play-cost-by-board-size).
- [ ] Trial a certified no-capture summary fast path in shared rules, reusing
  prepared liberty witnesses to avoid discarded child construction/repeated scans.
  Preserve splitting's use of actual child survivors. Unresolved
  candidates must use the authoritative validator. Obtain confirmation before
  modifying the sibling checkout; differential-check captures, suicide, joins,
  both colours and board sizes. Compare fixed seeded native searches, including
  value-only leaves, for throughput, peak memory and moves/visits/results; recheck
  trained schema-6 proposals rather than relying on old footprint timings.
- [ ] Only if unresolved candidates remain costly after that trial, profile
  `PreparedPosition::analyze_move` and test a general shared-rules summary-only
  path, preserving the child-survivor information needed by splitting.
- [ ] Parallelize/batch independent arena/rating games if evaluation dominates
  runtime; preserve paired seeds, recovery and promotion semantics.
- [ ] Optimize cached training loading/decoding/collation and transfers if data
  waiting remains significant.
- [ ] Investigate GPU-resident contexts if transfer costs justify them.
- [ ] Measure standalone rollout cost/strength before proposing its addition to
  the supervised loop/rating protocol.

Time-box performance experiments; keep them only for measured end-to-end benefit
within bounded memory. Keep model/search settings and source games fixed; check
decoded moves/visits/results when deterministic and report changed trajectories.
Use the [pipeline diagnostics](current/profiling.md), not isolated kernel timings.
Recheck settings on the trial workload/trained actor when available; this does not
block the first learning trial.

## Later: data coverage

- [ ] **Training/data coverage audit (lower priority):** Measure generated vs
  optimized positions, fresh-position exposure, replay reuse and eviction before
  use per board size, including policy-enabled positions and the availability-capped
  equal-position mixture. This is an unanswered coverage question, not an established
  explanation for the plateau; the fixed-window extra-training test did not support
  simply adding more epochs as the remedy. Change coverage/reuse only for a measured
  gap, assessing held-out losses and playing strength per wall-clock hour.

## Later integration work

- [ ] Integrate browser ONNX inference and verify parity/operator support.
- [ ] Move reusable components into the main ContinuGo repository with confirmation.
