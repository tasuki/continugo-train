# Graceful self-play interrupts

Implemented after cg14 iteration 12 recovered from a forced interruption with
out-of-order completed games and several small gap-filling attempts.

New loop/campaign runtimes use a cooperative native `--stop-file` request on the
first supervisor interrupt. Native workers stop admitting games, finish every
admitted game normally, emit SGFs and complete feature caches. The supervisor
waits without a timeout, retains its inherited locks and exits interrupted without
starting another stage. A second interrupt uses the existing process-group
SIGINT/TERM/KILL cleanup. Direct loop SIGTERM now follows the same supervisor
interrupt path; campaign supervisors already handle it that way.

The completed games form a contiguous index/seed prefix, so ordinary graceful
recovery runs the remaining tail as one batched command instead of filling sparse
gaps separately. Search, RNG, game completion rules and move caps are unchanged.
Statistics count only games actually generated, record the requested count and
mark an early stop; unstarted games are not classified as truncated.

Validation: 48 Python tests passed, including loop recovery and a real interrupted
CPU loop; native batching integration tests covered admitting zero games and
admitting/draining four of twenty queued games. A native CLI test requested 1,000
games, created the stop file after the first SGF, and verified clean termination,
a contiguous saved prefix, and accurate generated/requested counts. Native binary
unit tests passed. Repository-wide formatting checks also reported pre-existing
formatting differences in `src/inference/normalization.rs`; that unrelated file
was not changed.

**Existing cg14 frozen runtime was not modified or interrupted to adopt this.**
Applying it to that campaign requires an explicit stopped-runtime upgrade and a
supervisor restart; merely changing source cannot update a running process.
