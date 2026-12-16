# Current-score input: paired cg14 warm-start

## Experiment

Compared the original cg14 r0060 network with a treatment receiving the exact
pre-move current net score (side-to-move perspective, normalized by board area).
A separate zero-initialized projection injected this scalar into the existing
global context, so both arms began with bitwise-identical predictions. Final-score
targets, losses and existing features were unchanged; no future information was
supplied.

Both arms preserved weights, BatchNorm buffers and existing SGD momentum, and
used matched sampled positions and D4 augmentation. Each trained for 20 additional
sampled epochs of 65,536 positions at inherited LR **0.01**, on the frozen cg14
round-60 window: 6,114 training games / 837,158 eligible positions and 124 held-out
games / 16,992 eligible positions. Validation evaluated 10,818 positions per epoch.
There was one matched seed pair, no new self-play and no playing-strength test.

Artifacts, full curves and experiment details:
`scratch/20261215-223711-current-score-warmstart/` (`README.md`, `comparison.png`,
`index.html`, `measurements.jsonl` and `summary.json`). Treatment code/checkpoints
remain experimental and are not production-compatible. No model was promoted.

## Conclusions

**No clear, consistent benefit or harm was demonstrated.** Across the full curves,
the arms mostly track one another, repeatedly crossing; most differences are small
relative to epoch-to-epoch fluctuations. Training curves are also very similar.
This does not establish statistical equivalence or prove that the input is useless.

The final epoch alone looks mixed: outcome MSE improves (0.630 to 0.590) and
terminal-pass score MAE improves (10.31 to 9.15 points), while policy CE worsens
(5.866 to 5.921) and overall score MAE worsens (26.78 to 27.61 points). These are
endpoint observations, not robust treatment effects. In particular, the treatment's
positive final score bias is **not persistent**: both arms' biases swing strongly
positive and negative over training. An initial endpoint-based interpretation that
the input worsened policy/score prediction or introduced persistent optimism was
too strong and was corrected after reviewing the whole graph. More passing alone
would not establish better endgame decisions either.

## Possible follow-up

A matched repeat at **LR 0.0003** makes sense: the subsequent
[learning-rate sweep](2026-12-16-cg14-learning-rate-sweep.md) favored a much smaller
LR for this trained-network continuation. The large fluctuations at 0.01 make it
harder to assess a small architectural effect; a lower LR may give a clearer
comparison, but is not guaranteed to reveal a benefit.

Start both arms from the same original cg14 checkpoint, rather than comparing the
old treatment with a later baseline. Preserve matched momentum, sampling and
augmentation; change only the score input. Compare trajectories and a predeclared
late-epoch summary, not a selected endpoint, ideally across multiple paired seeds.
A BatchNorm-statistics-only control would help interpret common early gains.
Prioritize score calibration and endgame strata as well as policy/outcome metrics;
follow any reproducible improvement with search/endgame probes and playing-strength
tests before adopting it. Leaving the input out of the next production run is a
simplicity/readiness choice, not a demonstrated performance advantage.
