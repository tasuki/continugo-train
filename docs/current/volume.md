# Lineage self-play volume and training-window reach

Each lineage gets `artifacts/<lineage>/volume.csv` and `volume.png`. Newly frozen
loop runtimes update them after every completed iteration/model-saving stage,
independently of model-saving cadence, and before campaign ratings. The CSV
appends each completed iteration exactly once; the PNG is regenerated. Resume
only refreshes at the latest iteration, not once for every historical iteration.
Existing frozen runtimes are not modified by source changes.

Backfill or refresh manually:

```sh
PYTHONPATH=python .venv/bin/python -m continugo_train.plot_volume \
  --model-store artifacts/20261122
```

With no arguments, refresh all discovered lineage stores. `--model-store` also
accepts extra run paths as positional arguments. Historical runs are discovered
from saved model provenance; a running loop always includes itself even before
its first model is saved. Ordering is numeric cg family, then run name, then
iteration. CSV/PNG contain completed iterations only, not a fully generated batch
whose training has not finished. The old explicit-runs interface remains
available with `--output path.png` (CSV alongside).

## Plot

The two panels show generated games and positions per iteration. Dashed lines
show training-eligible volume. Counts exclude replay and bootstrap; positions
are recorded moves, not the number of optimizer samples drawn.

**Gold stars replace circles at the oldest source iteration still represented
in the final included iteration's training window, separately for each board
size.** `SZ` labels identify the sizes; sizes sharing a frontier share a star.
Stars are placed on the total-volume curves, not a separate per-size volume
series. The caption identifies the final included family/round.

Membership comes from that iteration's saved `replay` and `replay_splits`:

- Only `train` games count; older validation-only games do not extend the frontier.
- Exact SGF SHA-256 receipts trace inherited/bootstrap copies back into earlier
  runs in the same lineage, not merely their renamed paths or canonical game IDs.
  Canonical IDs can recur for identical short plays in many different rounds and
  therefore must not be used to date a retained SGF.
- This is the window actually used to train the last included checkpoint, **not**
  a prediction of the next iteration's window or an estimate from the window formula.
- If a size includes bootstrap/out-of-lineage games without a plotted origin, or
  historical split evidence is missing, the caption reports it rather than
  inventing an exact frontier.

## CSV and incremental cache

The CSV has only eight plain scalar volume/identity columns: `run`, `family`,
`iteration`, `global_iteration`, `games`, `eligible_games`, `positions` and
`eligible_positions`. No window cutoffs or diagnostic fields go into the CSV.
Window reach is computed only for the latest completed iteration of a run and
shown only for the final included iteration in the PNG. Internal cache details
are not CSV data.

`.volume-cache.json` caches run summaries and exact SGF origins using loop-state
device/inode/size/mtime/ctime signatures. File identity detects rapid atomic
checkpoint replacements even when size and timestamps coincide. Loop states must
be written via the loop's atomic checkpoint writer, not overwritten in place.
Unchanged historical loop states are not reread;
a loop hook uses its already-loaded current state. Recorded history is retained
after model pruning or loop-state archival. Keep this cache for incremental
refreshes. A lineage-local `.volume.lock` serializes writers. CSV backfills or
schema changes rebuild atomically; ordinary new iterations append without
rewriting existing rows.

Tests:

```sh
PYTHONPATH=python .venv/bin/python -m unittest discover -s tests -p test_plot_volume.py
```
