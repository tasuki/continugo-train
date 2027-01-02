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
  Below the plots, native champion head-to-head wins tables for **9×9, 13×13
  and 19×19** read champion registries and rated SGF headers/paths via
  `/api/champion-wins`. Only champion-history networks with recorded games on
  that board appear; wins and game links never pool board sizes.
  Both axes follow the lineage/family picker. Selecting one family includes
  **all its rated networks**, not just champions; broader views stay champions-only.
  Random is included only when a visible network has a recorded matchup against
  it on that board (including draws).
  Click a matchup to list its SGF and NN-report links. The standalone
  `champion-wins.html` is not used by the dashboard.
- **Iterations** (`?lineage=20261122&tab=iterations`): generated volume, exact
  training-window frontiers, small-eye-fill rates, game lengths, stacked timing,
  moves/s and outcomes.
- **Metrics** (`?lineage=20261122&tab=metrics`): train/validation losses and score calibration.
- **Games** (`?lineage=20261122&tab=games`): browse generated self-play by
  iteration and board size, then choose an SGF. The iteration list counts
  on-disk self-play SGFs and reads board sizes from their filenames, without
  loading training checkpoints. **Recent 100** also shows an active run's
  current iteration once it has SGFs, even before the volume export includes it.
  The `..` entry returns to the iteration list. The embedded ContinuGo viewer
  provides move buttons, a slider, recorded policy overlays and Left/Right
  keyboard replay. Refresh preserves the selected game and move. The
  `/api/training-games` endpoint reads SGFs directly, without opening `loop.pt`
  or starting inference. Prepared campaigns are discovered from their launch
  receipts as soon as their loop directory exists, without waiting for a
  completed-iteration volume row. A run can also register for Games before
  campaign launch with `runs/<run>/selfplay-source.json` containing `lineage`
  and `family`. Its on-disk iterations appear in Recent until superseded by
  normal volume rows, without registering any training metrics or ratings.
  Finished SGFs from active attempts are playable before adoption.
  Iteration and game number are linkable as `&iteration=1&game=17`; reloading
  restores that game. The first attempt's local file numbers anchor the
  iteration's starting seed. Later attempts use their seed offsets to recover
  the same iteration-wide game numbers, leaving gaps while games are still
  running. Changing family clears the game selection in the URL.
  The game list aligns game numbers, move counts and recorded results (no repeated
  board-size column). Wide layouts use a taller scrolling sidebar. Two slim
  black/white bars beside the board show recorded post-move win probability and
  score in **Black's perspective**. Numeric labels sit inside the stripes on the
  leading side (Black at the bottom and White at the top in landscape). When the SGF records
  `score_stddev`, the same score stripe blends between black and white across
  `mean ± σ`. The spread is printed next to the estimate in portrait and below
  it in landscape, and is also available on hover. The stripe only shows
  ±100 points: it clips the gradient without rescaling it and can be all one
  color. Without a recorded spread (or when σ is zero), it keeps the sharp split.
  The label retains the actual margin, and missing estimates (including the
  opening position) show `—`. These are recorded SGF evaluations
  (exact at termination), not new inference or policy-visit percentages.
  Above the board, the game's recorded komi and pass visits (count / total) are
  shown on the iteration/game/board-size line, separated by dots. Pass visits use the **next move's** policy annotation,
  which describes search at the displayed position; they show `—` when absent.
  Replay requires the prebuilt `../continugo/frontend/viewer/dist/continugo-viewer.js`
  bundle (or `CONTINUGO_VIEWER_BUNDLE`); build it in the sibling repository with
  `mise run //frontend:build-viewer`. Other overview tabs do not require it.
- **Empty-board policies** (`?tab=policies`): retained policy snapshots with a
  shared log-intensity scale, six boards per row (three on narrow screens).
  Uses the existing `artifacts/empty-board/data.json` images; no inference runs
  when viewing. Supports all lineages or a single lineage/family.
- **Policy & value** (`?tab=policy-value`): native dashboard maps and legends
  for policy, one-ply value and one-ply score across all six board sizes. The tab
  loads a small filtered checkpoint list, then fetches maps only for the chosen
  checkpoint. Buttons and Left/Right arrow keys switch checkpoints. Live refresh
  preserves the selection and only reloads its maps if more results are published.
- Add `&family=cg14` to focus any tab on one family. From the global Iterations or
  Metrics tab, choose a lineage to view its data; unrelated lineages are not pooled.

Breadcrumbs form the page heading and lead back from a family to its lineage and
the global overview. Direct, highlighted links switch lineages, cg families and
data tabs—no dropdowns. Navigation stays in the same page, with bookmarkable URLs
and browser Back/Forward support. Each graph has a static, non-clickable legend directly after its faint
in-chart label, containing only that graph's series and deduplicated markers.
The label and legend move together under the same corner-overlap rule; entries
wrap within the plot on narrow screens. There is no separate top legend. Hovering snaps to a recorded x position and
highlights the same column across the charts. One combined tooltip shows every
available board rating at that exact checkpoint, or the iteration's volume,
stages, throughput and outcomes, or all train/validation metrics at that epoch.
Missing data is not interpolated. No tab has a stats strip, zoom scrollbars or
wheel-zoom handlers. Data refreshes every 60 seconds while the tab is visible.
CSV downloads for the active tab are linked below.

The single page is `python/continugo_train/training.html`, with locally vendored
Apache ECharts 5.6.0 under `vendor/` (license and notice included). No CDN, npm
installation or frontend build is involved. The browser caches the versioned ECharts
file for a year. Game replay code loads on demand.
Tabs request their own data; Recent 100 uses a compact lineage-wide iteration index
instead of downloading unrelated CSVs. The page reuses recent CSVs and catalog data
when switching views, and the 60-second refresh fetches fresh data for the active view.

Ratings use **d · cumulative generated positions in the training lineage** on the
x axis, exactly like the existing PNGs. These are checkpoint `progress.data_positions`
counters, including inherited/bootstrap data, validation and truncated games—not
sums of `volume.csv`, game counts, optimizer samples or iteration numbers. Unknown
legacy counters are omitted explicitly. Portable saved-model metadata and the
pruned-model catalog supply these counters without opening checkpoints or runs.

Below the board ratings, a cumulative training-games panel shares the same d
axis and synchronized hover, with one series per family (or lineage globally),
not per board size. Its totals sum completed self-play `volume.csv` game counts
in `global_iteration` order and join checkpoints by source run/iteration. They
include validation and truncated games, exclude seed/imported data, and do not
reset when the replay window or checkpoint training split shrinks. The metadata
`training_games` field is a dataset-size counter and is not used for this chart.
Unknown generation totals are omitted rather than replaced with dataset sizes.
A single solid neutral-colour line, continuous across families, shows the exact
number of games in each checkpoint's training replay window (validation excluded),
exported to `training-windows.csv`
from the iteration's frozen replay and split assignments. Unknown split evidence
is omitted, not estimated. Both counts appear in the shared hover. The panel's
label and legend overlay its top edge without increasing the chart height.

The global rating overview shows only champion-history checkpoints, colouring
each lineage separately. Lineage views show all rated checkpoints, with each cg
family in its own stable colour, including its champion stars and error bars.
Compact ratings panels put a large, faint board-size label in the lower-left
corner instead of a title, share aligned cumulative-position axes, and label d
once below the final panel. The 9×9 panel is taller. In all-families views, 13×13
and 19×19 rating axes fit the visible ratings and deviations, as does 9×9.
Selecting a cg also fits the x range to its recorded positions; random is
omitted and boards without that family's data are hidden. They are current fits,
not historical snapshots. Champion stars come from
each lineage's promotion history.
Board-specific fits are independent; never combine rating scales. Each board pins
`cg12-r0060` to **1600**, with zero deviation. Other deviations are computed relative
to that fixed network, including random's nonzero uncertainty on 9×9. Error bars
show ±2 exported deviations, not a confidence interval. Random is shown at d=0
(no training) on 9×9 only; it is no longer the fixed reference. There are no
horizontal reference lines.

Iterations uses the same compact layout: full-width games, positions,
game lengths, timing, moves/s, eye fills, opposing stones in Benson-alive and outcomes panels with faint corner labels, aligned vertical gridlines
and one shared lineage-iteration axis at the bottom. Timing bars stack minutes
vertically at their numeric global iteration; missing rounds remain gaps rather
than shifting bars out of alignment. Hovering highlights the same iteration
across all charts, but the tooltip shows only the hovered chart's details.
Its title includes the iteration's recorded board sizes when available.
Timing details indicate estimates and partial data. Exact window-frontier stars
combine board sizes at the same source; their details appear on the games and
positions charts. Empty panels are
hidden and the axis label stays on the last panel with data. All in-chart labels
default to the lower-left corner. After rendering, filtering or resizing, a label
moves to the upper-left only if that corner overlaps less plotted data; ties keep
the lower-left position.

Metrics is also a compact full-width stack, with total loss slightly taller than
the other charts, in-chart lower-left labels, and one shared iteration axis. Each
point uses the iteration's final saved epoch. Loss ranges are autoscaled; coverage
uses a 0–100% axis. Missing metrics remain gaps. Hovering combines train and
validation values without rounding tiny losses to zero.

## Recorded eye-filling, game-length and final Benson diagnostics

```sh
mise run behavior-data
mise run behavior-data -- --model-store artifacts/20261122
```

This builds the CPU-only `behavior-audit` tool and incrementally writes
`artifacts/<lineage>/behavior.csv`. No games, neural inference or GPU work are
started. Overview startup also refreshes this CSV if the auditor is installed;
otherwise it warns and preserves existing files, without building anything.
New frozen loops refresh after self-play and completion, using a hash-pinned
copy of the auditor. Old frozen runtimes are not rewritten.

Inputs are **`loop.pt` → `iterations[].games`**, never an `attempt-0001` glob.
Abandoned/replay/bootstrap copies are not extra generated games. New SGFs are
SHA-256 verified against their loop receipts and replayed using shared rules,
including recorded ko recaptures. The existing geometric small-eye detector
labels actual noncapturing placements. This includes harmless fills: it is
**not a blunder or self-killing classifier**.

CSV `all`, `losing` and `winning` groups contain raw moves, eye fills and passes,
plus eye rates as fractions. Strata match the old diagnostic: recorded
**post-move** `win_pct <= 5` and `>= 95` from the mover's perspective. These are
expected-points estimates (draws count as half), not ground-truth outcomes or
pre-decision probabilities. `annotated_moves` exposes annotation coverage;
missing estimates belong to neither stratum. Zero-denominator rates are blank,
not zero. Mean/median length uses individual audited games, including truncations,
not optimizer samples or averages of per-size medians. `board_sizes` identifies
the actual recorded mix; compare like sizes, not apparent strength trends.

The final Benson diagnostic counts **uncertified stones whose centers lie in a
surviving vital region of an opponent certified chain**, combining Black + White.
Retained non-vital regions are excluded: they can contain whole living opponent
chains. This is a conservative leftover-stone diagnostic, not a complete dead-stone
solver. `benson_stones` is the summed count; `benson_games` counts naturally finished
games, including games with zero leftovers. Resignations/truncations are excluded,
not counted as zero. `mean_benson_stones` is their ratio (blank without finished
games). The graph sits between Eye fills and Outcomes and shows mean stones per
finished game; tooltips include the raw count and denominator. Version-1 caches
and CSVs remain readable; available source games are re-audited with the new tool.

Plots show the two stratified eye-fill rates, mean/median lengths and final Benson
mean. Only fully
covered batches are plotted. Partial results remain in the CSV and shared tooltip
with explicit audited/expected/recorded game counts. The tooltip also includes
all-move eye rates, passes, sizes and annotation coverage.

`.behavior-cache.json` retains per-SGF counts keyed by content and auditor hashes,
plus file/control-state identities; unchanged games are never replayed again.
Two native CPU workers are used by default (`--workers N` is available). A
lineage-local `.behavior.lock` serializes writers, and cache checkpoints make long
backfills resumable. Atomic CSV snapshots and cached receipts preserve history
after archival. Selection and analyzer hashes live only in the private cache,
not the public `behavior.csv`, so rebuilding an auditor does not create hash-only
CSV diffs. The selection identity prevents changed retries from inheriting old
counts. Legacy CSVs containing hash columns remain readable. Preserve the cache
when archiving SGFs; a hash-free CSV alone cannot validate a changed selection.
Audit/reporting
failures warn rather than abort training. Original scratch files are not changed.

The initial backfill covers **485 iterations / 49,840 games** across both lineages.
All 60 cg13 and all 60 cg14 iterations match the previous scratch diagnostic's
move/eye/pass counts and mean/median lengths exactly.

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
| `metrics.csv` | One row per saved epoch and train/validation phase; total loss, policy CE, value MSE, score MSE, ownership MSE, and (where logged) score NLL and one-sigma coverage |
| `timing.csv` | One row per recorded iteration; stage seconds, measured/estimated and complete flags, generated games/moves, moves/s |
| `draws.csv` | Fully recorded self-play batches; natural draws and truncations separately |
| `window-frontiers.csv` | Only proven per-size oldest sources from the existing volume cache, including the target training iteration |
| `behavior.csv` | Per-iteration eye-fill/pass counts and denominators, coverage, board sizes, mean/median game length, final Benson stone totals and finished-game mean |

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

Metric extraction uses the saved-epoch parser, including recovery-attempt
replacement rules. Score MSE measures the point prediction; Gaussian NLL is the
optimized score loss. The separate coverage chart shows the percentage of final
margins within the predicted mean ± one standard deviation (about 68% for a
calibrated Gaussian). Backfill is log-only; older logs without these diagnostics
leave gaps rather than implied zeros. Training/validation windows change between
rounds; losses are not fixed-dataset learning curves or strength measurements.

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
