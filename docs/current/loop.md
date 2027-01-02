# Restartable experimental neural self-play loop

`mise run loop` runs native self-play → growing training/validation windows → warm-start training →
ONNX export, with run-owned recovery. **Training does not run rating matches.**
It saves every round's model for separate evaluation under `artifacts/ratings/`.
It never automatically promotes a network; accepted publication follows the
[approval procedure](model-store.md#approval-operation).

## Three independent roles (v6)

New loops require score/ownership checkpoints and record independent outcome,
static-score and dynamic-score utility factors (defaults 1.0/0.1/0.3), plus the
dynamic center nudge and scale. The former `--score-weight` flag is removed. See [search defaults](constants.md#search-effort-and-action-selection)
and [auxiliary supervision](auxiliary.md).

| Role | Behaviour | Location |
|---|---|---|
| Training | Latest completed candidate; weights/optimizer progress survive interruptions | Campaign `loop.pt` and checkpoint |
| Experimental actor | Latest exported model generating the next self-play batch | Campaign `loop.pt` and export |
| Accepted | User-approved publication, or historical accepted model; may be absent | Store `LATEST-ACCEPTED` |

Initialization snapshots an unaccepted actor inside the campaign. After each
candidate is trained, exported and verified, it becomes the next actor. There is
no actor gate or evaluation verdict. Approval changes neither training nor actors.
The accepted head is only read at startup and iteration boundaries.

For a unified, repo-tracked launcher with per-campaign recipes, frozen code/binaries
and inherited window games, use the [campaign runner](campaigns.md). The commands below expose the
lower-level loop directly.

## Start, resume, inspect

Requires a full training checkpoint and the CPU/CUDA setup in [inference](inference.md).
The supervisor requires POSIX process groups and `flock`.

```sh
mise run loop -- --checkpoint PATH/TO/checkpoint.pt --model-store artifacts/LINEAGE --bootstrap-data PATH/TO/window-games --iterations 2 --games-per-iteration 10 --train-epochs 1 --steps-per-epoch 20
# Use the dated path printed by the first command:
mise run loop -- --output runs/YYYYMMDD-HHMMSS-loop --resume
# Increase the TOTAL iteration target, not an additional count:
mise run loop -- --output runs/YYYYMMDD-HHMMSS-loop --resume --iterations 3
mise run loop-status -- --output runs/YYYYMMDD-HHMMSS-loop
```

New loops reserve `runs/YYYYMMDD-HHMMSS-loop` (UTC, collision-safe). Explicit
`--output` paths are literal; resume must name the existing output. Status is
read-only and reports roles, cumulative progress, metrics, phase, disk and live logs.

Use `mise run loop -- --help` or the [constants and formulas inventory](constants.md)
for concurrency, training and cache defaults. Active slots are capped by
`--games-per-iteration`. `--positions-per-epoch` samples uniformly without
replacement from the eligible replay window before feature loading, with a fresh
seeded sample each iteration/epoch. Smaller pools are exhausted; zero disables
sampling. Validation remains exhaustive and uncapped by this sampling budget.
See [inference batching](inference.md#cross-game-batching).
`--device cpu` selects CPU. Play, training and export are separate supervised
processes; export verification uses CPU.

Resume restores frozen training/search configuration. Conflicting overrides fail;
the total iteration target may increase, never decrease. `--stop-after-iteration N`
pauses after that round without lowering the target. Resume without it to continue.
Self-play/feature executable hashes are checked on resume and around child stages.
Keep the same absolute path and compatible Python/rules/runtime versions. Do not
replace active binaries; changed generation executables require a new loop/fork.

**v1–v5 control files and old policy/value-only models are not resumed.** Preserve
historical campaigns with their frozen runtime; historical accepted bundles stay intact.

Existing v6 loops with embedded evaluation are detached on resume: obsolete rating
settings/jobs are removed from control state, with the original checkpoint preserved
as `before-standalone-ratings.pt`. An interrupted post-training evaluation does not
need to finish: its existing checkpoint/export is reused and the actor advances.
This does not delete old directories or reset the shared ratings ledger. The removed
`--gate-*`, `--reference-*`, `--adaptive-*`, `--evaluation-interval`, `--actor-policy`
and evaluation-enabling flags are no longer loop options.

## Milestone saving, separate ratings

`--save-model-every 1` (the default) saves independent checkpoint and ONNX copies in
`artifacts/models/<family>/rNNNN/`, alongside small portable `metadata.json`. Original campaign files stay
intact. No window-game copy, hardlink, approval or rating match is created. Saving is
idempotent; resume repairs a missed save after a state-commit interruption without
retraining. `--save-model-every 0` disables it.

Training creates no `gate/`, `reference/`, `initial-reference/` or
`adaptive-ratings/` jobs and does not register models or update rating plots.
Evaluate saved models separately:

```sh
mise run rate-saved -- --model-store artifacts/LINEAGE --family cg5
mise run rate-saved -- --model-store artifacts/LINEAGE --resume
```

The standalone evaluator owns champion challenges and post-promotion history
calibration against the defeated champion and other available historical opponents,
including random. There is no separate mandatory random calibration batch.
Successful challenges **automatically replace the evaluation champion**, initially
the random bot; publication is still a separate user decision. See
[evaluator budgets and thresholds](constants.md#6-evaluation-champions-and-ratings). The shared evaluator state/log and champion lineage live under `artifacts/ratings/`;
SGFs live under `artifacts/sgfs/SS/YYYY-MM-DD/` (zero-padded board size `SS`), with no duplicate game ledger. See
[evaluation](evaluation.md). Ratings never affect training or actor selection.

## Randomized policy-search budget

`--simulations`, `--policy-simulations` and `--policy-search-probability` configure
the cheap and expensive search budgets and their mixture; see
[search defaults and expected-work formula](constants.md#search-effort-and-action-selection).
The tier is sampled before search from a separate per-game seeded RNG, independent
of position evaluation, search RNG consumption and worker scheduling. Within the
expensive tier, neural training tapers visits toward the cheap cap and policy
weight toward `0.1` if the last three raw post-move estimates agree that one side
is above 95%. Cheap, fixed-budget, bootstrap and evaluation searches are unchanged.

Cheap and expensive searches also have separate exploration and move-temperature
profiles. Defaults are uniform proposal fractions **0.10 / 0.25**, top + exploratory
cells **32+0 / 32+16**, and early → late move temperatures **0.50 → 0.10 / 0.75 → 0.15**
(half-life 19 for both). Cheap settings use the unprefixed search/temperature/cell
flags; expensive settings use matching `--policy-...` flags. These heuristic defaults
are heuristic rather than benchmark-proven. Rated and all other play use **32+0**,
independently of bundle metadata. Existing frozen campaigns (including cg14) and
their binaries/artifacts are unchanged; recorded self-play settings remain frozen on resume.

Expensive neural self-play roots also receive
[coarse-cell Dirichlet noise](constants.md#search-effort-and-action-selection);
cheap moves remain noise-free. Existing frozen campaign binaries need an explicit
runtime upgrade or fork to adopt it.

Only expensive positions contribute policy cross-entropy. Cheap positions retain
outcome, final-score and ownership supervision, subject to sampling caps and natural
completion. SGFs retain real visits and a per-move `policy_weight`; adoption
validates their correspondence, including the prescribed cap and weight on games
marked with the reduction schedule. Logs report `samples` and `policy_samples` separately.

`--policy-search-probability 0` restores fixed-budget, all-policy self-play; `1`
uses the expensive tier (with reductions where applicable) every move. When enabled, cheap
simulations must meet the [minimum search budget](constants.md#search-effort-and-action-selection)
and expensive simulations must be at least the cheap budget.
Existing loops missing these settings resume with randomization disabled. Budgets
remain frozen. Legacy/bootstrap games retain their original policy supervision.
See [randomized search](inference.md#randomized-policy-search-caps).

## Training and validation windows

`--warm-start-optimizer keep` is the default. SGD settings, architecture, feature
density and clipping inherit from the training parent; `--lr` may override learning
rate. Local epoch/step counters restart per job; cumulative
[network counters](training.md#network-names-and-cumulative-progress) continue.
Seeds and generated-row accounting are frozen; recovery never double-counts work.

The trainer's `best.pt` is a within-job diagnostic. The loop exports the **latest
completed epoch**, not a loss-selected promotion. Training always starts from the
latest candidate.

Training uses **KataGo's combined position window**, based on `d` after the
current self-play round. The [window formula and parameters](constants.md#katago-position-window-the-default)
define its capacity `W`.

Round `W` up to an integer position. Select the **combined window first**, without
consulting train/validation labels. Divide `ceil(W)` into per-size position budgets
proportional to **board side length × configured size weight**; with equal weights,
19×19 receives 19/9 times the capacity of 9×9. Cap budgets by available positions
and redistribute unused capacity in the same proportions. Keep the newest whole
eligible games within each size until its budget is met; rounding and the final
game per size may overshoot. All local rounds and explicit bootstrap games are
candidates, and canonical duplicates count once. Fixed game/iteration limits do
not cap this mode. This retention weighting does not change training-sample weights.
Frozen runtimes and already selected windows retain their original selection.

**Split the selected window afterward**, using `validation_fraction`
(see [split defaults](constants.md#katago-position-window-the-default))
and permanent game-level holdouts stratified by resolution. Existing assignments,
including inherited pool pins, never change. Only selected unseen games get new
assignments; there is no separately filled validation window and no pulling older
held-out games from outside the chosen window. Both splits must be nonempty; a
window lacking a usable holdout fails rather than leaking validation into training.
Corpora, budgets and splits are frozen per round for recovery. Validation subsets
may change, so validation loss is not a fixed-cohort benchmark. See the
[formula sample table](constants.md#katago-position-window-the-default).

KataGo is the only window policy; there are no fraction, fixed-game or
fixed-iteration overrides.

`--fresh-min-percent` (default `0`) optionally puts a **floor**, per board size,
on the training positions drawn from local self-play and games explicitly marked
fresh by the parent checkpoint. It does not change window selection, validation,
or the per-size training budget. After ordinary position sampling, only enough
older positions are swapped out to reach the floor; larger fresh shares are kept.
The sampler never repeats a row to satisfy the floor and fails if a selected size
has too few fresh training positions. Seed fresh games for every size before
turning on a positive floor in a mixed-size loop. Use `--positions-per-epoch`, not
`--steps-per-epoch`, with a floor. Once inherited games leave the replay window,
the training mix is entirely fresh.

Supply `--bootstrap-data` explicitly; source manifests do not import an original
corpus. Missing ancestral SGFs cannot be sampled merely because their identities
appear in a checkpoint. The selected corpus must contain both splits. Truncations are excluded;
each generation round needs a completed policy-labeled game. Rust validates moves,
policy, score and job/model identity. See [training](training.md).

Default `--sizes 9,11,13,15,17,19` uses ascending board order with equal weights:
`--size-weights 9:1,11:1,13:1,15:1,17:1,19:1`. These weights apply to generation,
window selection and training/validation sampling. Generation scheduling and
training sampling policy are separate settings. Generation defaults to one size
per iteration in ascending order (9/11/13/15/17/19); cg13's explicit recipe uses
its own order and `--size-sampling available` for an availability-capped training mixture. `samples_by_size` reports actual counts.
`uniform` restores literal cycling; zero weights exclude a size. Explicitly
selecting a different size also requires a positive weight for it.

## One board size per generation iteration

Generation cycles through `--sizes` in the supplied order, one
size per self-play iteration. It does **not** change the replay/training mix.
Game counts default to `round(150 * 9 / size)`: **150, 123, 104, 90, 79, 71**
for sizes 9, 11, 13, 15, 17, 19. No recipe overrides are needed.
Explicit `--games-per-iteration N` uses a fixed count instead;
`--games-by-size` overrides both with positive counts for every supplied size.
Sizes must be unique and have positive training weights. Self-play uses 32
concurrent games sharing batched inference (up to 32 queries per batch).
There is no generation-schedule option.

Seed ranges follow cumulative **planned game counts**, not iteration count times
a fixed count. Partial attempts keep their original size/seed/index on recovery;
the cycle and counts are frozen on resume. Replay continues to include all
positive-weight sizes, and `--size-sampling available` can ramp up training shares
as new sizes become available. See [cg13 mixed boards](mixed-boards.md).

## Operating safeguards and interruption

Preserve weights/optimizer progress; resets and architecture changes are explicit.
Inspect losses, samples, SGFs, pass/game-length and completion statistics, throughput,
memory and disk. Pause for nonfinite values, invalid data, collapse or resource
problems. Loss alone is not strength; use separate evaluation to measure progress.
Explicit retention and recovery are in [model storage](model-store.md).
`--resume --migrate-storage` detaches legacy storage references without launching jobs.

`loop.pt` is an atomic orchestration checkpoint, not an alternate game format.
SGFs are authoritative. Resume adopts immutable snapshots, completed self-play and
published exports; regenerates only missing/invalid partial games into new attempts;
and resumes contiguous completed epochs with optimizer, holdouts and counters intact.
Partial epochs are not saved. Training/actor state is restored from run-owned files,
never interpreted as publication permission.

During self-play, the first Ctrl-C (or SIGTERM to the supervisor) requests a
**graceful drain**: stop launching games, let every active game finish normally,
save its SGF and finish its feature cache, then exit without starting training.
There is no drain timeout; large-board games can take hours. A second interrupt
forces child-process-group cleanup and may discard unfinished games. Completed
games form a contiguous index/seed prefix, so normal graceful recovery needs only
one remaining tail batch rather than many singleton gap attempts.

This applies to newly frozen runtimes. Existing frozen campaigns keep their old
interrupt behavior until explicitly upgraded; changing source does not upgrade a
running process. Other stages (training, evaluation, export) retain their normal
interrupt/cleanup behavior. Direct native self-play supports `--stop-file PATH`:
creating that file requests the same drain; direct native signals are not a drain
request. Statistics distinguish actually generated games from `requested_games`
and mark `stopped_early`; unstarted games are not counted as truncated.

Inherited OS locks prevent racing a live child. Never unlink `.loop.lock` or a live/malformed
`.train.lock` to bypass it. This is process-interruption safety, not end-to-end
power-loss or bitwise GPU reproducibility. Window limits bound active selection,
not total disk use or the ancestral holdout ledger.
