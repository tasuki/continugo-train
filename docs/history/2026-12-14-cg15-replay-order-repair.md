# cg15 inherited replay ordering repair

The stationary oldest-source stars exposed an ordering bug in checkpoint-only
campaign preparation. cg15's recipe imports `artifacts/20261122/models/cg14/r0060/checkpoint.pt`.
The trainer manifest is path-sorted, not newest-first. Turning that order into
bootstrap ranks caused new cg15 games to displace newer ancestral games while
retaining older ones. cg12–cg14 bootstrap queues were checked against exact SGF
provenance and were newest-first within each board size; cg15 was not.

## User-approved interruption and repair

- Sent one SIGTERM to cg15 supervisor PID 3519754. No further signal was sent.
- Waited for all 71 iteration-12 19×19 games to finish naturally; all 71 feature
  caches were built before the supervisor exited.
- Backed up `loop.pt`, frozen `campaign.py`, `runtime.json` and `launch.json` under
  `runs/20261213-cg15/runtime-updates/replay-order-20261214/`.
- Matched all 6,238 bootstrap SGF hashes to cg14's source loop provenance. Assigned
  explicit newest-first `replay_rank` metadata and sorted the bootstrap queue.
  Detached bootstrap dictionaries before adding metadata to preserve historical
  replay records that share dictionary references.
- Applied only explicit-rank sorting support to cg15's frozen `campaign.py`, and
  updated that file's SHA-256 pin in both runtime and launch receipts. No native
  binary, search/training option, model, optimizer, split or historical corpus was
  changed. Backup, migration script and `audit.json` record the operation.
- Resumed with `mise run campaign -- runs/20261213-cg15/cg15.json`; supervisor
  PID 3986890 recovered all 71 games without regenerating them. Completed
  iterations 1–11 were checked for exact structural equality against the backup.
- Iteration 12 selected 6,391 games (6,269 train, 122 validation), 882,703 eligible
  positions against target 882,295. Training resumed from iteration 11 with the
  inherited optimizer. Actual oldest training sources became lineage iterations
  187/188/189/190/185/192 for boards 9/11/13/15/17/19 respectively.

Maintained campaign code now recovers loop-derived checkpoint replay ordering
from source loop provenance rather than pathname order. Normal future family
continuations should use `source_loop` and `source_round`, retaining the ordered
replay directly, rather than checkpoint-only reconstruction. Historical cg15
iterations remain honest records of the windows actually used; they are not
rewritten to pretend the repair applied earlier.

Validation: 16 campaign tests, 9 growing-replay tests and 28 loop tests passed.
