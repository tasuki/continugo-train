# Training-feature sidecars

SGFs are authoritative. A disposable binary sidecar, enabled by default, caches all eligible
training positions for one SGF, independently of model architecture, seed, split,
optimizer and epoch. This avoids repeated Rust feature extraction during offline
comparisons. It is not a full-domain inference cache.

```text
attempt-0001/
  game-000001-size9-seed123.sgf
  features/
    game-000001-size9-seed123.cfeat
```

## Defaults

New self-play jobs automatically build sidecars after saving completed MCTS/neural
training games. Random games, truncated/unlabeled/no-policy games, stdout previews,
and arena/rating games do not get training caches. Generation timings exclude the
post-generation build. Cache failure fails the job visibly but preserves its SGFs;
an explicit cache build or training with `--feature-cache auto` can finish missing
caches after interruption.

New training jobs default to `--feature-cache require`: **all selected train and
validation positions must already be cached**; a missing cache fails rather than
silently extracting or building features. For imported SGFs, run the explicit
builder below or select `--feature-cache auto` to prepare missing sidecars before
epoch 1. Warm-starting a new job uses the new default rather than inheriting its
parent's cache I/O policy. Strict resume restores the saved policy unless explicitly
overridden. Cache mode alone does not change SGD/batch settings.

Self-play controls: `--no-feature-cache`, `--feature-cache-workers N` and
`--feature-cache-density N`; see [cache build defaults](constants.md#durable-formats-and-caches). Standalone binaries use `CONTINUGO_PYTHON`
and `CONTINUGO_FEATURE_BIN` if set, otherwise the project's Python and release feature
binary. Loops pass their actual Python/feature binary, density and cache opt-out.
`loop --feature-cache off` disables both creation during generation and cached
training. No retrofit of frozen campaign runtimes is performed.

## Explicit build and strict consumption

```sh
PYTHONPATH=python .venv/bin/python -m continugo_train.feature_cache \
  --data PATH/TO/SGFS --workers 4 --feature-binary target/release/features

PYTHONPATH=python .venv/bin/python -m continugo_train.train \
  --data PATH/TO/SGFS --output scratch/YOUR-TIMESTAMP-train \
  --feature-cache require --device cuda
```

Cache modes (`--feature-cache`):

- `auto`: build missing sidecars and use cached features. Stale,
  incompatible or corrupt caches fail clearly; they are not silently replaced.
- `off`: unchanged live extraction, without creating or reading sidecars.
- `prefer`: use compatible sidecars; fall back to live extraction only when missing.
  Stale/incompatible/corrupt caches are errors, not silent fallbacks.
- `require` (default): every requested position must be cached; sample loading starts no Rust
  feature server. Initial corpus inspection still validates SGFs using Rust.

Cache mode can be changed on resume without changing sampling or training targets.
The low-level training loader also defaults to `require`. Explicit `auto` supports
concurrent first access to a missing game. Same-process builds are synchronized; concurrent independent
writer processes fail clearly on the per-sidecar lock rather than racing publication.
The live pipeline profiler explicitly uses `off` so its extraction/IPC measurements
remain meaningful and it does not create sidecars.

The builder validates existing sidecars fully and skips rebuilding them. Use
`--rebuild` explicitly to replace incompatible or damaged sidecars. It never edits
SGFs. One writer lock per sidecar, temporary sibling files and atomic rename prevent
partial publication; errors clean up the writer's temporary file/lock. Following a
hard process termination, remove a stale `.cfeat.lock`/temporary file only after
verifying no builder is alive. Inputs must remain immutable during building/training.
Caches themselves must also remain immutable during training.

## Container version 1

- Prefix: `CGCACHE1`, little-endian u64 footer offset, SHA-256 of footer bytes.
- Independently zlib-compressed (level 3) existing `CGFEAT02` packets, one per ply.
- Small JSON footer: SGF SHA-256, validated Rust game metadata, feature schema,
  feature names, density, target format, explicit semantic revision, extractor
  binary SHA-256 (provenance only), compression
  identifier, and index entries `(ply, offset, compressed bytes, raw bytes, raw SHA-256)`.

The JSON is only metadata/indexing, never tensor storage or an alternate game record.
All arrays remain lossless FP32/integer data in their existing packet representation.
Record bounds, index coverage, compressed stream length/termination and checksums
are validated. There is no quantization or changed policy/label interpretation.
Compatibility checks use schema, feature names, density, target format, domain,
codec/container version and explicit `SEMANTICS_VERSION`, **not** the extractor
executable's hash. Performance-only recompiles therefore reuse existing sidecars;
binary SHA-256 remains recorded as provenance. SGF and packet/footer hashes still
validate input identity and corruption. Existing sidecars without an explicit
semantic revision are revision 1. Bump `SEMANTICS_VERSION` when feature/target
meaning changes without a schema/target-version change; those changes still
require explicit rebuilding. Do not bump it for performance-only changes.

The loader keeps at most eight sidecars open per worker, decompresses only requested
positions, and preserves the existing plan order, shuffling, batching, policy masks
and game-disjoint splits. It does not preload the whole corpus or store model outputs.

This first version repeats ownership/static fields inside each packet. Deduplication
and specialized packing can be added after measurement; preserving exact existing
packets makes the first implementation easy to validate. Disk use scales with
positive-target cell coverage, not just the number of raster cells.

## Measurements

See [the network-size experiment](../history/2026-11-11-network-size-comparison.md)
for the scratch equality/size/throughput pilot and real-run additive cache build.
Short hot-cache benchmarks do not guarantee full-corpus throughput or GPU saturation;
decoding, collation, transfers and tiny batches can become the next bottlenecks.
