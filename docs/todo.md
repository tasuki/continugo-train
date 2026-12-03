# ContinuGo AI — Open work

This is a living document.
Remove tasks when implemented.
Prioritize playing strength per wall-clock hour, not profiling for its own sake.

## cg13: learning plateau — agreed next checks

- [ ] **Priority 1 — fixed-set evaluation:** Compare existing checkpoints on the
  same validation corpus, reporting policy, value, score and ownership losses
  separately by board size and game stage. Current campaign validation windows
  and board-size proportions change between rounds; aggregate curves cannot
  establish per-board convergence. Include policy target entropy and KL divergence
  alongside cross-entropy to separate changing targets from better prediction.
- [ ] **Finish the running 13×13 tournament**, then assess early vs late cg13
  checkpoints using direct matchups/group-level results, not whichever individual
  checkpoint currently peaks. Ratings and ±1-deviation bars are noisy; do not
  diagnose regression from an early peak against a single opponent.
- [ ] **Follow with representative 19×19 tests**, not another full round robin by
  default. Do not assume the 13×13 findings necessarily transfer to 19×19.
- [ ] **Audit actual use of good self-play data:** fresh-position exposure,
  positions evicted before use, and policy-enabled samples per board size. Plausible
  finished games are useful evidence; do not presume bad outcome labels explain
  the flat value loss. Check whether useful material is insufficiently trained on.
- [ ] **Controlled follow-up after the fixed-set diagnostics:** Consider a matched
  larger-network comparison. Capacity, broader opponent/data mixtures,
  stronger-search targets and shared-head/board-size interference remain hypotheses,
  not established diagnoses. Deprioritise LR changes for now.

Any promotion requires playing-strength evidence and explicit user approval;
better losses alone are not sufficient.

## cg13: return on expensive large-board self-play

- [ ] **Training/data coverage audit:** Measure generated vs optimized positions,
  fresh-position exposure, replay reuse and eviction before use **per board size**,
  including policy-enabled positions and the availability-capped equal-position
  mixture. Investigate coverage or reuse changes only where measurements identify
  a gap; assess held-out losses and playing strength per wall-clock hour.
- [ ] **Self-play batching:** Investigate why larger inference
  batches do not improve large-board self-play throughput despite spare VRAM.
  Measure actual batch occupancy, queue waits, active games/tail effects, CPU
  rules/feature preparation, GPU utilization and inference/transfer time. Sweep
  concurrent games and inference batch limits separately on fixed models/search
  settings and board sizes; distinguish capacity limits from poor batch filling
  or CPU-bound work. Keep only measured end-to-end gains and check trajectories.

 ┌───────┬───────┬────────────────┬────────────┬────────────────┐
 │ Board │ Games │ Avg moves/game │ Moves/iter │ Self-play time │
 ├───────┼───────┼────────────────┼────────────┼────────────────┤
 │  9×9  │ 150   │  65            │  9,744     │  34 min        │
 ├───────┼───────┼────────────────┼────────────┼────────────────┤
 │ 11×11 │ 123   │  86            │ 10,521     │  48 min        │
 ├───────┼───────┼────────────────┼────────────┼────────────────┤
 │ 13×13 │ 104   │ 133            │ 13,878     │  85 min        │
 ├───────┼───────┼────────────────┼────────────┼────────────────┤
 │ 15×15 │  90   │ 193            │ 17,392     │ 127 min        │
 ├───────┼───────┼────────────────┼────────────┼────────────────┤
 │ 17×17 │  79   │ 279            │ 22,047     │ 196 min        │
 ├───────┼───────┼────────────────┼────────────┼────────────────┤
 │ 19×19 │  71   │ 350*           │ 24,850*    │ 275 min*       │
 └───────┴───────┴────────────────┴────────────┴────────────────┘

## Later, only for a measured bottleneck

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

## Later integration work

- [ ] Integrate browser ONNX inference and verify parity/operator support.
- [ ] Move reusable components into the main ContinuGo repository with confirmation.
