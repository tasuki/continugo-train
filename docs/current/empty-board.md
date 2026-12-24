# Empty-board reports

The maintained generators live in `python/continugo_train/empty_board/`. Install
plot dependencies (`pip install -e '.[plot]'`) and build the release Rust feature
server before evaluating uncached models. Run from the repository root:

```sh
export PYTHONPATH=python
# Point at an existing report directory to reuse its results and caches.
d=scratch/20261124-empty-board-coarse-timeline
.venv/bin/python -m continugo_train.empty_board.timeline --output "$d"
.venv/bin/python -m continugo_train.empty_board.policy_value --output "$d"
```

Both commands default to `artifacts/empty-board/` when `--output` is omitted.
This repository-relative default is hardcoded in each generator. Newly frozen
[campaign supervisors](campaigns.md#empty-board-reports) refresh the timeline at
each completed iteration and policy/value at rating boundaries, before ratings.
Existing frozen supervisors are unchanged. CLI refreshes take per-report locks
to avoid concurrent writers to the shared output/cache directory.
Generated reports/caches are not source files. The policy timeline HTML is
self-contained and opens without a server; Policy & value is a dashboard tab.
Regeneration reuses unchanged evaluations without new neural inference.

## Policy timeline

`timeline` discovers every `artifacts/*/models/` store and its retained models,
ordered by lineage, numeric cg family, then round. There are no lineage or family
allowlists. It recovers actual iteration board sizes
from `runs/*/loop/loop.pt`; mixed-size iterations have a snapshot for each size.
Pruned models are not reconstructed. The position is empty, Black to move, komi
0. Raw coarse probabilities include pass in the softmax denominator.

- `policy-timeline.html`: static, non-clickable contact sheets, with a shared log-intensity
  color scale. No sliders, playback, enlarged inspection panels, or embedded raw
  cell arrays.
- `data.json`: full probabilities, metadata and cached shared/local images.

Evaluation reuse is keyed by checkpoint path, SHA-256 and board size. Cached
shared images are recolored if the global maximum changes. Checkpoint hashing
and loading are reused across board sizes; fully cached refreshes do not start
a feature server. No standalone overview PNG is generated. Historical feature
schemas are replayed through the current feature server, not historical search.

## Policy versus one-ply value

`policy_value` uses the same discovered lineage/family/round order. It includes
every fifth saved round (5, 10, 15, …) and any other checkpoint with rated games,
without family-specific exceptions. Ratings are discovered across each store's
`networksNN.csv` files (and legacy `networks.csv`); ratings files are optional. Each model has policy and one-ply
value maps for sizes 9, 11, 13, 15, 17 and 19, always komi 0.

Open `/training?tab=policy-value` for checkpoint selection, keyboard navigation,
pass summaries and provenance. `policy-value-index.json` lists checkpoints and
completed board sizes. The dashboard reads images and summaries from the selected
checkpoint’s rendered cache only; it does not fetch the history or raw cell
arrays. No standalone Policy & value HTML is generated. All policy panels share a
fixed 0.00%–15.00% logarithmic scale (higher probabilities saturate); values share a
fixed −1 to +1 scale and scores use −20 to +20 points. Each legend appears once and
uses the NN viewer's exact color transfer functions.

Use `--include-model cg14-r0040` (repeatable) to include an explicitly saved
checkpoint before it has rating results. Explicit models are deduplicated and
sorted with the default selection by lineage, family and round. A qualified name
such as `20261122/cg14-r0040` selects a specific lineage; this is required if
multiple stores reuse the same model name. Duplicate IDs also get lineage-qualified
labels/cache paths. Campaign hooks qualify the checkpoint about to be rated.

A child move is the integer midpoint of the coarse cell's intersection with
legal board bounds; cells without legal placements are blank. White-to-move
child values/scores are negated for Black. These are network predictions, not
search results, cell averages or measured win rates.

`policy-value.json` and `policy-value-cache/` retain full raw results. Cache keys
include checkpoint SHA-256, size, komi and diagnostic version. Valid results are
published before any missing evaluations start; pending panels update on the
dashboard’s next live refresh. Each grid's raw cache is written immediately;
the large aggregate JSON is written at startup and completion (also on ordinary
exceptions/Ctrl-C), rather than after every grid.

To populate the new dashboard index from an existing evaluation cache without
running inference, run `PYTHONPATH=python .venv/bin/python -m
continugo_train.empty_board.policy_value --publish-only` from the repository root.
The dashboard uses the default output directory (`artifacts/empty-board/`).

### Performance and parallelism

- Neural value forwards are batched, not one forward per cell. Defaults:
  **16 positions per batch**, **4 PyTorch CPU threads**. Batches run sequentially;
  PyTorch parallelizes the operations within each batch. Channels-last tensor
  storage accelerates CPU convolutions without changing feature layout/meaning.
- **2 independent Rust feature servers** extract positions concurrently. Each
  client's IPC stream is used serially; output order matches the input positions.
  The pool persists across grids, and each model is loaded once for all its
  missing board sizes. Fully cached refreshes start neither servers nor models.
- Panel images/summaries are cached in memory and in
  `policy-value-cache/*.rendered.json`, keyed by evaluation identity, checkpoint
  path and rendering version. Incremental publishing rerenders only new/changed
  panels. Bump `RENDER_VERSION` after changing image-generation semantics.
- Work is CPU-only, bounded by batch size and worker count, and does not modify
  model stores or campaigns. More threads/bigger batches are not always faster.

Tune resource usage explicitly, for example:

```sh
.venv/bin/python -m continugo_train.empty_board.policy_value \
  --batch-size 16 --feature-workers 2 --threads 4
```

A different `--output` directory has different caches: copy the existing
`policy-value-cache/` and timeline `data.json` there to avoid reevaluating models.

Keep the JSON/cache files for incremental refreshes. If inference or feature
semantics change deliberately, invalidate affected caches (or bump the
policy/value version) before refreshing. Opening-statistics reports are separate
and are not generated by these commands.

Tests:

```sh
PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -p test_empty_board.py
```
