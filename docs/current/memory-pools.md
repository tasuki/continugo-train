# Native reusable memory pools

Feature extraction and batched inference borrow size-classed host buffers from
process-wide, per-element-type pools. Buffer leases return their allocations on
drop, including error/unwind paths. Every checkout initializes the requested
region, including padding; old feature values cannot leak into subsequent work.
Live leases have exclusive ownership and cannot alias another checkout.

Backing storage uses power-of-two size classes, at least 64 KiB, and can reuse a
block up to twice the requested class. Shape changes can grow a vector; the grown
allocation is retained for later reuse. Empty buffers do not allocate.

## Budget

`CONTINUGO_BUFFER_POOL_BYTES` is read once per process:

- Default: `25769803776` bytes (24 GiB).
- `0`: disable retention, useful for comparisons.
- Other nonnegative integer: maximum **combined idle backing-buffer capacity**
  across all pooled element types.

This is neither a startup reservation nor a process RSS limit. Active leases,
allocator metadata, game/search state, cached encoder contexts, ONNX Runtime and
GPU allocations are outside the idle-retention budget. Idle blocks remain until
process exit; returns that would exceed the budget release their storage instead.
A small workload will retain much less than 24 GiB.

## Coverage

Pooled storage currently includes:

- Coarse feature rasters and supersampled group canvases.
- Reduced raster planes, liberty-center accumulation and footprint counts,
  footprint interval scratch and output planes.
- Per-candidate move-feature rows and legal masks.
- Batched encoder coarse inputs and scorer spatial/exact/action-ID inputs.
- Policy normalization scratch.

The ONNX inputs use lifetime-bound mutable tensor views rather than the
slice-input constructor (which copies the entire slice in our ONNX binding).
The buffer cannot be resized or recycled until its view is dropped. Execution is
synchronous; this is not an asynchronous transfer-buffer implementation.

This does **not** eliminate every small allocation. Prepared rule analyses,
geometry objects, collection metadata, search nodes, final policy arrays and
encoded-context cache entries still have their existing allocation strategies.
It also does not implement incremental parent-to-child feature updates or enlarge
the separate exact-state encoder cache.

## Diagnostics and validation

Selfplay prints `reusable buffers` totals and includes `buffer_pool` in
`--stats-json`: requests, reuses, cumulative fresh checkout capacity, current idle
capacity, peak idle capacity, and configured budget. These counters cover pooled
checkout sites, not every allocation in the process (including later vector growth).

The 9x9 comparison driver and raw results live in
`scratch/20261209-memory-pools/`; cache request-trace analysis is separate in
`scratch/20261209-cache-study/`. Frozen/running campaign executables are not updated
by source edits or builds.
