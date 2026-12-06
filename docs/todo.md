# ContinuGo AI — Open work

This is a living document.
Remove tasks when implemented.
Prioritize playing strength per wall-clock hour, not profiling for its own sake.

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
