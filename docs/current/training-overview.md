# Browser training overview

```sh
mise run play
# http://127.0.0.1:9072/training
```

No model, native build, inference runtime, sibling frontend build, or separate web
server is needed for the overview. Add `--model PATH` to enable the existing play
UI and persistent bot on the same server. `--port N` changes the default 9072.
The server binds to localhost and intentionally exposes repository files, including
`/artifacts/`, `/runs/`, and the entire Python package at `/continugo_train/`.
Do not expose it to an untrusted network.

## Navigation and plots

- **Ratings** (the default, `/training`): current lineage champions and separate
  rating graphs for **every available board size**. No board-size switcher.
- **Iterations** (`?lineage=20261122&tab=iterations`): generated volume, exact
  training-window frontiers, stacked timing, moves/s and outcomes.
- **Metrics** (`?lineage=20261122&tab=metrics`): five train/validation loss curves.
- Add `&family=cg14` to focus any tab on one family. From the global Iterations or
  Metrics tab, choose a lineage to view its data; unrelated lineages are not pooled.

Breadcrumbs form the page heading and lead back from a family to its lineage and
the global overview. Direct, highlighted links switch lineages, cg families and
data tabs—no dropdowns. Navigation preserves the active tab and uses bookmarkable
URLs. Each tab has one static, non-clickable chart legend at the top; legends
are never repeated inside plots. Hovering snaps to a recorded x position and
highlights the same column across the charts. One combined tooltip shows every
available board rating at that exact checkpoint, or the iteration's volume,
stages, throughput and outcomes, or all train/validation metrics at that epoch.
Missing data is not interpolated. No tab has a stats strip, zoom scrollbars or
wheel-zoom handlers. Data refreshes every 60 seconds while the tab is visible.
CSV downloads for the active tab are linked below.

The single page is `python/continugo_train/training.html`, with locally vendored
Apache ECharts 5.6.0 under `vendor/` (license and notice included). No CDN, npm
installation or frontend build is involved.

Ratings use **d · cumulative generated positions in the training lineage** on the
x axis, exactly like the existing PNGs. These are checkpoint `progress.data_positions`
counters, including inherited/bootstrap data, validation and truncated games—not
sums of `volume.csv`, game counts, optimizer samples or iteration numbers. Unknown
legacy counters are omitted explicitly. Portable saved-model metadata and the
pruned-model catalog supply these counters without opening checkpoints or runs.

The global rating overview shows only champion-history checkpoints, colouring
each lineage separately. Lineage views show all rated checkpoints, with each cg
family in its own stable colour, including its champion stars and error bars.
Compact ratings panels put a large, faint board-size label in the lower-left
corner instead of a title, share aligned cumulative-position axes, and label d
once below the final panel. The 9×9 panel is taller. In all-families views, 13×13
and 19×19 rating axes start at 1600. Selecting a cg fits the x range to its recorded
positions and fits each board's y range to its ratings and deviations; random is
omitted and boards without that family's data are hidden. They are current fits,
not historical snapshots. Champion stars come from
each lineage's promotion history.
Board-specific fits are independent; never combine rating scales. Error bars show
the exported deviation, not a confidence interval. The 9×9 random reference is
100, shown as a champion star at d=0 (no training). There are no horizontal
reference lines; no random-bot point is shown on 13×13 or 19×19.

Iterations uses the same compact layout: full-width games, positions, timing,
moves/s and outcomes panels with faint corner labels, aligned vertical gridlines
and one shared lineage-iteration axis at the bottom. Timing bars stack minutes
vertically at their numeric global iteration; missing rounds remain gaps rather
than shifting bars out of alignment. Estimated/partial styling and tooltip details
are retained. Exact window-frontier stars combine board sizes at the same source;
their details are in tooltips instead of repeated annotations. Empty panels are
hidden and the axis label stays on the last panel with data. All in-chart labels
sit in the lower-left corner.

Metrics is also a compact full-width stack, with total loss slightly taller than
the other heads, in-chart lower-left labels, one shared epoch axis and autoscaled
loss ranges. Missing saved epochs remain gaps. Hovering combines train and
validation values for all five losses without rounding tiny losses to zero.

## Data and runtime updates

Startup incrementally refreshes the lineage training CSVs. To backfill without
starting the server:

```sh
mise run training-data
mise run training-data -- --model-store artifacts/20261122
```

Each lineage gets:

| File | Records |
| --- | --- |
| `metrics.csv` | One row per saved epoch and train/validation phase; five losses |
| `timing.csv` | One row per recorded iteration; stage seconds, measured/estimated and complete flags, generated games/moves, moves/s |
| `draws.csv` | Fully recorded self-play batches; natural draws and truncations separately |
| `window-frontiers.csv` | Only proven per-size oldest sources from the existing volume cache, including the target training iteration |

`volume.csv` and `networksNN.csv` remain the existing canonical summaries. Training
CSVs use `family`, `iteration`, and `global_iteration`, with `run` retained as
provenance/disambiguation. Metrics additionally have `epoch`, `global_epoch`, and
`phase`. Numeric family order and within-run iteration order match volume plots;
lineage-wide epochs are stitched across jobs, preserving missing-epoch gaps.
Network IDs remain unchanged in rating summaries to preserve their consumers.

Newly frozen runtimes publish CSVs after each saved training epoch, latest model
saving/volume update, and timing update (including interrupted iterations). CSV
publication runs independently of matplotlib; a failed plot cannot prevent it.
Existing PNG reports and commands continue to work. Reporting failures warn rather
than abort training. Previously frozen, hash-verified campaign packages are not
rewritten; startup/backfill reads their logs and journals without modifying them.

Loss extraction uses the existing saved-epoch parser, including recovery-attempt
replacement rules. Training/validation windows change between rounds; losses are
not fixed-dataset learning curves or measurements of playing strength.

Timing uses the existing stage collector: arena is subtracted from evaluation;
failed work counts, downtime between resumes does not. Historical log-lifetime
estimates remain explicitly marked and may include pauses/omit unknown overhead.
Throughput is **recorded generated moves / self-play-stage elapsed seconds**,
including caches and retries, not native search-only speed. A partial batch,
self-play stage without a successful completion, or missing denominator yields a
blank rate, never zero or an invented estimate.
Search budgets and board-size mixtures affect this aggregate rate.

`.training-cache.json` caches each discovered run's parsed records using file
identity/size/nanosecond timestamps. A lineage-local `.training.lock` serializes
writers; atomic snapshots avoid partial CSVs and allow updated live timings or
recovery epochs without duplicates. Unchanged files are not rewritten. Recorded
history survives archival/pruning of loop states; without the internal cache,
tracked CSVs seed the retained history, so a fresh checkout does not erase it.
Saved-model provenance, launch receipts (including unsaved actors), and existing
volume history discover runs. Keep the cache for fast incremental refreshes;
with sources present it is rebuildable.
`/api/training` supplies only a small live lineage/file catalog; plots fetch the
CSVs directly. Viewing never starts training, evaluation, or inference.
