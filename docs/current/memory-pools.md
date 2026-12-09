# Native reusable memory and encoder cache

## Shared byte budget

`CONTINUGO_RETAINED_MEMORY_BYTES` is the process-wide budget for **cached encoder
payloads plus pooled backing buffers** (idle or checked out), across all models.
Default: `25769803776` bytes (24 GiB). There is **no cache entry-count limit**.
The cache fills as real states are evaluated; storage is not allocated at startup.

This is not a process RSS limit: game keys, slab/hash metadata, unpooled working
allocations, temporary vector growth, externally held references to evicted contexts, allocator overhead,
ONNX Runtime and GPU allocations are outside retained-payload accounting. Leave
RAM for those allocations and other processes. Shared reservations are released
when entries are removed, caches are cleared/dropped, or pooled backing storage
is actually released. Checked-out pool buffers keep their reservation, so a filling
cache cannot steal their capacity and force repeated allocation.

## Encoder cache

`--cache-bytes` sets a per-model payload limit, additionally bounded by the shared
budget. Python selfplay/play/arena defaults to 24 GiB. `--cache-bytes 0` disables
caching. There is no `--cache-positions` option or corresponding config field.

The host cache retains spatial/cell encoder outputs, ownership, scalar estimates
and optional proposal geometry. Hash-indexed lookup narrows candidates, but exact
Game equality (including history and komi) determines a hit. Hash collisions cannot
return another state's context. LRU updates and slab slot reuse avoid linked-list
node allocations and linear scans over the cache. Hashing still reads game history.
Duplicate insertions replace the existing entry rather than consuming another slot.

On budget pressure the cache evicts its least-recently-used entries. If it has no
entries left to evict, it can release idle pool storage before retrying. It never
retains oversized contexts. Clearing a cache retains reusable slab/hash capacity,
but releases context reservations and game keys.

## Reusable buffers

Feature extraction and batched inference borrow size-classed host buffers from
process-wide, per-element-type pools. Leases return storage on drop, including
error/unwind paths. Every checkout initializes the requested region and padding;
live leases have exclusive ownership and cannot alias another checkout.

Backing storage uses power-of-two size classes, at least 64 KiB, and can reuse a
block up to twice the requested class. Shape changes can grow a vector; the grown
allocation is retained for later reuse. Empty buffers do not allocate.

`CONTINUGO_BUFFER_POOL_BYTES` independently caps idle buffer capacity (default
24 GiB), still subject to the shared budget. `0` disables reuse. Pool returns that
cannot fit either budget release their storage. Environment limits are read once.

Pooled storage includes coarse rasters, supersampled group canvases, reduced raster
planes, liberty/footprint scratch, candidate move features/legal masks, encoder
coarse inputs, scorer spatial/exact/action-ID inputs and normalization scratch.

ONNX inputs use lifetime-bound mutable tensor views rather than the slice-input
constructor (which copies the entire slice in our binding). The buffer cannot be
resized or recycled until its view is dropped. Execution is synchronous.

This does **not** eliminate every small allocation, implement incremental
parent-to-child feature updates, or pool the storage inside cached encoder contexts.

## Diagnostics and validation

Selfplay prints reusable-buffer counters and includes `buffer_pool` and
`retained_host_memory` in `--stats-json`. The latter reports the shared budget,
current accounted retention and peak accounted retention. Pool counters report
requests, reuses and cumulative fresh checkout capacity; they do not count every
allocation or later vector growth. Cache occupancy/hits/misses/evictions are in
`inference`. High buffer reuse avoids allocation, not encoder computation.

9x9 drivers and results: `scratch/20261209-memory-pools/`,
`scratch/20261209-cache-study/`, and `scratch/20261209-byte-cache/`.
Frozen/running campaign executables are not updated by source edits or builds.
