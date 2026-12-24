# Game contexts

Defaults for **new** runs; resumed runs retain recorded settings. Python's
[`SelfplayConfig`](../../python/continugo_train/selfplay.py) owns common playing
defaults, shared by the loop and direct self-play commands. `EvaluationConfig`
owns evaluation budgets, shared by the evaluator and arena command. Native workers require these values. Use the `mise` launchers for defaulted
commands. Rated komi is Rust-owned: ordinary Python callers omit it.

| Context | Simulations per search turn | Played move | Komi | Move cap |
|---|---|---|---|---|
| Training self-play (loop or direct command) | Randomized cheap/expensive budgets | Temperature-sampled visits | Randomized training komi | Generation cap |
| Bootstrap (untrained MCTS with rollout leaves) | Fixed bootstrap budget | Temperature-sampled visits | Same randomized komi | Generation cap |
| Evaluation (evaluator or arena command) | Fixed evaluation budget | Maximum visits | Fixed rated komi | Evaluation caps |
| Cross-lineage comparison | Inherits lineage A's evaluator | Maximum visits | Configurable fixed komi | Inherits lineage A's evaluator |
| Interactive browser play | Per-request override | Maximum visits | From game/SGF | No worker-enforced cap |

See [search budgets](constants.md#search-effort-and-action-selection),
[generation caps](constants.md#1-boards-and-self-play-generation),
[evaluation settings](constants.md#6-evaluation-champions-and-ratings) and
[komi settings](constants.md#coordinates-and-inputs)
for current values.

Launching a command directly does not create another playing context. All modes
share the [common search defaults](constants.md#search-effort-and-action-selection).
The evaluator inherits its source loop's search settings, then freezes them.
Maximum-visits selection breaks ties randomly.

Neural evaluation (including reference and cross-lineage matches) and interactive
browser play share resignation. Search picks the candidate move first, then the
usual one-decimal post-move `win_pct` (from the mover's perspective) must be
strictly below 1% for five consecutive own turns. A value of 1% or higher resets
that player's streak; opponent turns do not count. A naturally finishing move
is played and scored. Otherwise, resignation leaves the fifth candidate unplayed
and records `B+R` or `W+R`, plus `CGRESIGN` in the SGF root with the unplayed
`candidate` in SGF notation and its `win_pct`. The browser reconstructs the
streak from the current branch's move comments. Resigned games provide rating
evidence, never training labels. Training self-play and bootstrap never resign.
Frozen existing evaluator runtimes are unchanged; the policy applies when using
the updated runtime.

Self-play uses the [decaying, board-scaled temperature schedule](constants.md#search-effort-and-action-selection). Only expensive training searches receive policy
supervision; naturally completed cheap positions retain outcome/score/ownership
labels. Bootstrap explicitly uses a cheap fixed budget and completed random
rollouts for leaf evaluation; it has no learned policy to improve.

The [size list and training weights](constants.md#1-boards-and-self-play-generation)
control the board mixture. Rated games
use same-seed, same-size, color-swapped pairs. Direct random play never searches
and avoids own-eye filling. Move caps truncate rather than force scores;
truncations do not update ratings. Ratings never select the training actor or
publish an accepted model. See [evaluation](evaluation.md), [loop](loop.md) and
[constants](constants.md) for details.
