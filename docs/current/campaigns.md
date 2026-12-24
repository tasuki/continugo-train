# Recipe-driven campaigns

Campaign recipes live in their ignored campaign directories under `runs/`.
Only common orchestration is committed, in `python/continugo_train/campaign.py`.

The continuing artifact lineage is **`20261122`**, including cg14 and future
families. Standalone-checkpoint continuations default to that store; an explicit
`lineage: "20261122"` is also valid. Reuse its existing evaluator and champion history. Date-stamped campaign directories do not imply new artifact
lineages. Create a separate lineage only on explicit user request.

From the repository root:

```sh
mise run campaign -- runs/20261114-cg9-geometry/cg9.json --prepare-only
mise run campaign -- runs/20261114-cg9-geometry/cg9.json
# Resume, optionally increasing the TOTAL target:
mise run campaign -- runs/20261114-cg9-geometry/cg9.json --iterations 30
```

The first invocation builds current native binaries and freezes the Python package,
recipe and binaries into the recipe's output directory. `runtime.json` records
SHA-256 fingerprints and source revision. The supervisor re-execs that frozen
package; children use it too. Subsequent invocations verify rather than overwrite
it. Changed recipes/runtime require a new campaign. `--prepare-only` builds and
prepares window games/checkpoints but launches no games or training. Newly frozen
forks hardlink compatible caches into `seed-data/features/`, following any symlinks
in the source campaign to the actual cache files. Missing or incompatible caches,
and caches that cannot be hardlinked across filesystems, are rebuilt locally. The
loop also hardlinks its bootstrap caches rather than symlinking them.

Once fork preparation succeeds (`status.json` says `prepared` after
`--prepare-only`, or `launch.json` has been written), the new fork no longer needs
ancestral cache paths. Unlinking the old caches won't break the new fork, but may
break older runs that still need them, including older frozen runs using symlinks.
Only caches not retained by another hardlink free disk space. Keep the SGFs,
checkpoints, and loop state if you still need them for recovery or other forks.
Preparation reports progress on stdout; redirect stdout/stderr to
`<output>/run.log` for unattended runs.

The launcher passes an absolute `CONTINUGO_VIEWER_BUNDLE` path to the frozen
runtime so rating reports can find the shared viewer outside the campaign tree.
By default it uses `../continugo/frontend/viewer/dist/continugo-viewer.js`; build
that bundle with `mise run //frontend:build-viewer` in `../continugo`, or set
`CONTINUGO_VIEWER_BUNDLE` to override it. This also applies when resuming older
frozen campaigns; their runtime files do not need modification.

## Fresh lineages

A fresh recipe uses `"fresh": true`, a new `lineage`, `family`, `output`,
`iterations`, `rating_every`, and a `bootstrap` object with `games` and `rollouts`.
It has no source checkpoint, source round or tuning overrides. For example:

```json
{
  "fresh": true,
  "family": "cg11",
  "lineage": "20261122",
  "output": "runs/20261121-121524-cg11",
  "iterations": 60,
  "rating_every": 5,
  "bootstrap": {"games": 500, "rollouts": 1}
}
```

Run it with the same `mise run campaign -- PATH/TO/recipe.json` command.
Fresh preparation generates new non-neural MCTS games with completed random
rollouts, then invokes initial training without overriding trainer defaults.
The loop also uses its current defaults, with only executable/store paths set.
The runtime is frozen before any work starts. `--prepare-only` freezes a fresh
recipe's runtime **without** generating games or training.

Fresh preparation refuses an existing lineage store, partial bootstrap or
uncommitted initial training job rather than silently adopting or overwriting it.
Inspect/discard a failed preparation before retrying. Once preparation commits,
normal loop recovery applies. No ancestral games, optimizer, holdouts or ratings
are imported. Rollouts are bootstrap-only; neural self-play remains unchanged.

## Forks

For family-to-family continuations, **use `source_loop` and `source_round`**,
not `source_checkpoint`. The loop's replay queue preserves recency; a trainer's
path-sorted manifest does not. For example, a continuation of cg14 round 60 uses
`"source_loop": "runs/20261207-074439-cg14/loop", "source_round": 60`,
alongside the matching `parent_sha256`. Reserve checkpoint-only imports for
cases where the source loop is genuinely unavailable, not normal family forks.

A fork recipe pins a completed source round/checkpoint and gives only family, output,
iteration/rating cadence and loop-setting overrides. The runner inherits the
parent's search/training configuration, model, SGD momentum, cumulative counters,
D4 setting and ancestral split ledger. All new forks use the KataGo combined
position window (retaining whole games), even when the parent used a legacy
window. There are no fractional or fixed-window recipe overrides. See
[training/validation windows](loop.md#training-and-validation-windows).
It copies the round's ordered training/validation windows,
validates game hashes/caches and changes checkpoint family identity only.
`launch.json` records effective settings, seed counts and checkpoint/runtime hashes.
No optimizer reset or automatic publication is performed.

The common supervisor handles locks, signal interruption, status, window ordering,
cache propagation, runtime verification and optional synchronous shared-champion
challenges before the next generation. `rating_every: 0` disables those challenges;
saving cadence is a separate loop option. The first challenge in a new lineage
initializes its evaluator against random; later challenges resume it. Existing
shared ratings retain their frozen evaluation protocol. Resume after termination with the same command; do not
run an old campaign launcher concurrently. Logs/status are under the recipe's
output directory, including `run.pid`, `status.json`, `loop/loop.log` and stage logs.

## Lineage volume

Newly frozen loops append completed-iteration volume to
`artifacts/<lineage>/volume.csv` and regenerate `volume.png` after every iteration,
independently of model-saving/rating cadence. Gold stars mark the oldest source
iteration still in the latest training window for each board size, using actual
training-split replay membership. See [volume reporting](volume.md).

## Empty-board reports

Newly frozen campaign supervisors refresh the [empty-board reports](empty-board.md)
synchronously at saved iteration boundaries:

- `policy-timeline.html` after each completed iteration/model save, including when
  `rating_every` is zero.
- Policy & value dashboard data (`policy-value-index.json` and rendered caches)
  inside the existing `rating_every` boundary check,
  **before** `rate_saved` runs. The current saved checkpoint is
  explicitly included even though it has no ratings yet. Already completed
  evaluations are not rerun.

Both reports discover lineage stores under repository `artifacts/*/models/`,
ordered by lineage, numeric cg family, then round, without hardcoded allowlists.
Outputs/caches remain in repository `artifacts/empty-board/`. Report subprocesses
use the maintained repository Python package and release feature server, not the
frozen training package. Their logs are
`loop/iteration-NNNN/empty-board-timeline.log` and `empty-board-policy-value.log`.
Successful report stages are recorded in the iteration state; failures stop before
ratings and are retried on resume. Resume skips redundant historical timeline
refreshes. Report writers take per-report locks to serialize concurrent refreshes.

This does not modify existing frozen runtimes or already-running supervisors;
those retain their original hooks. Standalone `rate_saved` invocations do not
trigger these campaign hooks. Missing value grids can take minutes to compute
before ratings start; existing evaluations and rendered images are reused.

## Standalone checkpoint continuations

A recipe can use `source_checkpoint` and `parent_sha256` instead of
`source_loop` / `source_round`. It also supplies `family`, `output`,
`iterations` and `rating_every`; `lineage` defaults to the continuing `20261122`
store. Preparation imports the checkpoint's complete
manifest corpus and permanent split ledger, preserving weights, BatchNorm,
optimizer and cumulative counters. Source checkpoint and every SGF are hash-checked;
compatible feature caches are reused read-only. For loop-derived corpora, source
loop provenance is required to restore newest-first replay ordering; path order
must never be used as recency. Plain offline corpora retain their supplied order.
Prefer the loop-state fork described above for normal family continuations.
Loop settings come directly from
current `LoopConfig` defaults, not from an ancestral campaign. No tuning overrides
are necessary. Preparation freezes everything before generation starts.

Champion challenges use 9×9, independently of training sizes. After promotion,
anchor matches also use 13×13 and 19×19. Existing shared evaluators retain their
frozen native runtime, search settings and move caps.

## Iteration timing

The [browser overview](training-overview.md) at `mise run play` → `/training`
combines lineage-wide timing, moves/s, losses, volume and ratings. New runtimes
maintain `artifacts/<lineage>/metrics.csv`, `timing.csv` and `draws.csv` as well as
the existing PNGs; `mise run training-data` backfills completed campaigns.
New frozen runtimes also hash-pin `behavior-audit` and maintain lineage
`behavior.csv` from actual generated SGFs after self-play and completion.
`mise run behavior-data` backfills eye-fill/length diagnostics without inference.

New campaigns automatically maintain **`timing.png`** beside `metrics.png` (both
under the campaign directory and `loop/`). Stacked bars show self-play and feature
caches, window preparation, training including validation/checkpoints, arena games,
evaluation/reporting, export, model saving, and other orchestration overhead.
Arena is subtracted from the evaluator total, so it is not counted twice; reporting
includes joint rating fits, plots and neural-viewer generation.

Stage durations are appended to `loop/iteration-NNNN/timing.jsonl` using monotonic
clocks. Failed/interrupted work counts; downtime between resumes does not. Timing
is diagnostic, not a training checkpoint or game ledger. No command/recipe option
is needed to enable it. A newly frozen runtime includes the recorder automatically.

For existing frozen campaigns, generate an ad-hoc chart without stopping training:

```sh
mise run plot-timing -- --run runs/20261114-cg9-geometry
# Explicitly keep an older running campaign's two images refreshed:
mise run plot-timing -- --run runs/20261114-cg9-geometry --watch-pid SUPERVISOR_PID
# Exclude reconstructed historical estimates:
mise run plot-timing -- --run runs/EXAMPLE --measured-only
```

Old rounds without journals are **hatched estimates**, using process-log birth and
last-write timestamps plus native arena-game durations from the shared evaluator
log. They can include pauses within a reused log; unknown setup/selection/saving
and between-process gaps are omitted. They are not exact total wall-clock times.
Filesystem birth times must be available (GNU `stat`); unknown spans are omitted.
Faded bars indicate partial measured rounds. The current cg9 chart is generated
this way; its already-running frozen supervisor is not modified or interrupted.
An explicitly launched external plot watcher refreshes both cg9 images on control
state changes, polling every 30 seconds, and exits with its supervisor. It is not
part of the campaign launcher. Newly frozen campaigns use the normal measured
stage hooks and automatically update both images after each iteration, including
interrupted/failed iterations.

## cg13

See the [mixed-board recipe](mixed-boards.md): cg12 round 60 continuation, one
board size per iteration in order 9/13/17/11/15/19, size-dependent game counts,
availability-capped equal-position training shares and area-limited GPU
microbatches with logical optimizer batches of 64. Legacy campaign defaults are
unchanged. The recipe has not been launched by implementing this feature.

## cg9

`cg9.json` forks cg8 round 5 (the latest completed round) with current code/binaries,
including default schema-5 `geometry-v2-frontier` proposals (budget 16).
It retains cg8's size-9, 100 games/round, 1,000-game combined training/validation window, exhaustive one-epoch
training, D4, jigo-as-loss and randomized 100/400 search (25% expensive policy
positions). Rounds 1–54 used inherited batch size 2; following the user's explicit
stop/change request, round 55 onward uses the shared default batch size **32**.
The unfinished round-55 epoch restarts from round 54 with momentum and its selected
corpus preserved. See the [batch-size adoption record](../history/2026-11-16-cg9-batch32.md).
It uses seed 99100000, saves every round and requests a shared
champion challenge every fifth round. Initial target: 20 rounds. No historical
campaign is modified by preparing a new fork.

For continuation after completed round 35, cg9's runtime/config is explicitly
upgraded to the one-third cumulative training-window policy. Round 36 onward uses
separate, permanently pinned training/validation pools; completed round corpora are
unchanged. The campaign subsequently resumed; its current total target is 60 rounds.
The later batch-32 adoption does not change this window policy.
