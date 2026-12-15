# ContinuGo AI — Open work

This is a living document.
Remove tasks when implemented.
Prioritize playing strength per wall-clock hour, not profiling for its own sake.

## Eye filling and search reliability — top priority

Evidence and replayable cases: `scratch/20261214-eye-filling-investigation/`
(`README.md`, `tree-trace/`, `budget-500/`). In cg15 r12 game 69, search can
omit every reply capturing Black's 32 stones, or discover a capture but dilute
it with simulations where White exposes its own 114 stones. Increasing the
budget to 500 did not reliably prevent this. Distinguish raw neural priors,
sampled candidates, expanded moves and MCTS visit targets. The original game's
internal tree was not recorded; scratch traces use new seeds.

Study these **KataGo precedents**, not as a claim that KataGo had our exact bug
or that its implementation can be copied unchanged into continuous Go. Sources
below are pinned to commit `3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9`.

- [ ] **Value-weighted backups / reducing dilution by bad opponent replies:**
  Study KataGo's `downweightBadChildrenAndNormalizeWeight` and
  `valueWeightExponent`: children bad for the player choosing them receive less
  backup weight. Compare an adaptation against our mean over all simulation
  returns, particularly when a strong opponent capture has already been found.
  Preserve perspective/sign conventions; avoid replacing averages with a blind
  minimum over noisy one-visit evaluations. Separately test targeted tactical
  re-search or implicit-minimax blends if needed. [Backup implementation][kg-backup].

- [ ] **Bounded score utility, separating static and dynamic components:**
  Compare our unbounded linear points utility against KataGo-style bounded
  arctan utility. The static component is centered at score zero; the dynamic
  component is centered near the current root's expected score, nudged toward
  zero, with the center held common across the search. Both are separate from
  win/loss utility and account for predicted score uncertainty. Test bounded
  static utility first, then dynamic centering/weights separately: dynamic
  centering deliberately preserves incentives to gain points while ahead, not
  an anti-eye-fill rule or a guaranteed-win safeguard. Check board-size scaling,
  terminal scores, komi, and the influence of +200-point opponent-blunder lines.
  [Utility and center][kg-utility], [arctan transform][kg-arctan],
  [root center calculation][kg-center].

- [ ] **Candidate availability versus a permanently sampled queue:** KataGo's
  board-action PUCT can consider previously unexpanded legal moves; contrast that
  with our fixed IID coordinate queue (31 draws at 100 simulations, 68 at 500,
  under widening 3). Study replenishing queues as nodes receive more visits and
  reserving important verified legal capture witnesses, including at opponent
  nodes. These are proposed continuous-Go adaptations, **not claims that KataGo
  implements our proposed tactical reservation**. Do not equate including a
  capture with declaring it good, or blindly enumerate a million coordinates.
  Measure omission, admission delay, revisits after finding a refutation, and
  wall-clock cost. [KataGo action selection][kg-selection].

- [ ] **Endgame safeguards against pointless filling and suicides:** Study
  `rootEndingBonusPoints` and `rootPruneUselessMoves`. KataGo explicitly documents
  repeated opponent passes followed by territory filling/suicides; its pruning
  restricts moves in either player's pass-alive area after four opponent passes.
  Its small ending bonus discourages territory filling with capture, connection,
  ko and rules-dependent exceptions. Our ownership-based penalty already has
  the same 95% activation threshold, but misses the fatal points with ownership
  estimates below that threshold: increasing its maximum does not fix that.
  Compare a strong geometric own-eye-fill preference and suitable safety checks;
  do not conflate filling an own eye with capturing dead opposing stones for
  cleanup. We have not demonstrated a useful own-eye-fill sacrifice in these
  cases. A terminal-winning-pass override is a separate, explicit objective
  decision, not a general tactical fix. [Endgame implementation][kg-ending].

- [ ] **Validate the search teacher before resuming training:** Freeze the known
  failures plus independent controls across board sizes: legal captures, actual
  eye fills, sacrifices, ko, cleanup, and positions where passing is wrong.
  Compare matched-budget and matched-wall-time searches across seeds; inspect
  selected moves, capture coverage, reply strength and backed-up values, not
  only geometric eye-fill rates. Follow with paired full games. Only then test
  reanalysis/new policy targets and further training; do not indiscriminately
  relabel all captures as good or turn an experimental safeguard into production
  behavior solely because it passes this example.

[kg-backup]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchupdatehelpers.cpp#L428-L514
[kg-utility]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchhelpers.cpp#L274-L294
[kg-arctan]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/neuralnet/nninputs.cpp#L48-L62
[kg-center]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/search.cpp#L1227-L1255
[kg-selection]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L702-L754
[kg-ending]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchhelpers.cpp#L311-L435

## Training efficiency experiments — next priority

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
