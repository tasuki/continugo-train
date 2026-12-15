# Value-weighted backups: implementation and g69 comparison

## Change

`src/search.rs` now rebuilds each internal node's value from its current child
aggregates plus retained direct leaf evidence, instead of accumulating every
historical simulation return. There is no optional mode or new setting.
Neural and unguided search use the same replacement.

The adaptation follows KataGo, pinned to
`3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9`:

- [`downweightBadChildrenAndNormalizeWeight`](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchupdatehelpers.cpp#L428-L514)
- [`recomputeNodeStats`](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchupdatehelpers.cpp#L173-L340)
- [`valueWeightExponent` constructor default, 0.5](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchparams.cpp#L33)
- [Student-t distribution, three degrees of freedom](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/search.cpp#L67)

For each child with known evidence count `n`, compute its utility `Q` from the
player choosing that child, and the count-weighted mean `M` over children.
Then:

```
stdev = sqrt(1e-8 + 1/(1.5*sqrt(n)))
z = (Q-M)/stdev
weight = n * sqrt(StudentT3CDF(z) + 0.0001)
```

Normalize weights to the original total child evidence count. Retain the node's
direct leaf evidence at its original weight. Use the same weights for the shared
jigo penalty, so flipping perspective never turns a known draw into a win.
The CDF is analytic rather than KataGo's table interpolation. We do not adopt
noise pruning, visit subtraction, uncertainty weights or score-moment reconstruction.
Utilities are already transformed at leaves; no arctan is applied to an average score.

Actual visit counts remain actual visits: PUCT exploration, widening, mandatory
candidate evaluation, move sampling and policy targets are unchanged. Unknown
rollouts contribute no evidence; unvisited exact terminal passes gain no fake
visits or backup weight. Root useless-move costs remain outside backed-up utility.

## Comparison protocol

Baseline: working `src/search.rs` at revision
`9e15bfda66c572b5a9a4b31941f0e9758d9b8281`, copied before edits.
Actor: `artifacts/20261122/models/cg15/r0011`, CUDA, context cache 512 MiB.
Position: `scratch/20261214-eye-filling-investigation/cg15-r12-g69.sgf`.
No training or model modifications.

Scratch evidence and reproducible drivers:
`scratch/20261214-value-backups/` (`build.py`, `run.py`, `summarize.py`,
`baseline.jsonl`, `weighted.jsonl`, `summary.json`). The drivers copy search and
its helper modules, append observation-only snapshots, and compile with release
library dependencies. They use the normal production `simulate_neural` methods.

Matched seeds 0–15, widening 3, exponent 0.5, cpuct 1.5, independent exploration
0.1, 32 top / 0 exploratory cells, root penalty 5 points, no root noise:

- Ply 277: replay the unsafe Black eye fill, then search White as a **non-root**
  node for 35 visits. This preserves the descendant-node sampling convention;
  both probes use a zero score center, not a center inherited from a live root.
- Ply 276: full-root searches of 100 and 500 simulations, 16 seeds each.

Both live variants use **current bounded utility defaults** (1 outcome + 0.1
static + 0.3 dynamic), not the old linear utility used in the original trace.
The earlier recorded numbers must not be presented as a matched live baseline.

## Results

### Frozen historical dilution case: fixed child values and counts

A separate one-level counterfactual reweights the archived child35 frontiers,
without changing child evaluations, topology, visits or deeper backups. This
isolates the weighting mechanism; it is **not a replay of the old search**.

| Original seed | Capture visits | Old Black mean | Reweighted Black mean |
|---|---:|---:|---:|
| 0 | 15 | +0.42939 | -0.11244 |
| 1 | 20 | +0.06341 | -0.45930 |
| 2 | 17 | +0.28128 | -0.26493 |
| **3** | **9** | **+0.62248** | **+0.27024** |
| 4 | 17 | +0.22269 | -0.29514 |
| 5 | 19 | +0.15904 | -0.39900 |
| 6 | 0 | +1.07345 | +0.97530 |
| 7 | 0 | +1.04685 | +0.96126 |

In seed 3, the unsafe move changes from above the exact safe pass's **+0.56549**
to below it. The exact 17-child frontier is now a Rust regression test. The two
capture-omission cases remain optimistic, as expected.

### Live searches using current bounded utility

| Measurement, 16 seeds | Mean backup | Value-weighted backup |
|---|---:|---:|
| White capture found at ply 277 / 35 visits | 9/16 | 9/16 |
| Mean Black utility, those nine runs | -0.40598 | **-0.90818** |
| Mean Black utility, seven omission runs | +1.13949 | +1.13245 |
| White chooses capture by maximum visits | 9/16 | 9/16 |
| Black chooses safe terminal pass, ply 276 / 100 | 16/16 | 16/16 |
| Black chooses safe terminal pass, ply 276 / 500 | 16/16 | 16/16 |

The capture visit counts in the 35-visit node probes are identical seed by seed;
therefore their substantially less optimistic Black values are not explained by
allocating more simulations to captures. Weighting reduces dilution directly.

The full-root baseline already passes in every tested run. **No improvement in
selected root moves is established here.** The exact original B277 coordinate
is admitted in only 2/16 roots at budget 100 and 3/16 at budget 500, for both
variants. Its White reply subtree contains zero capture visits at budget 100;
at budget 500 the total is two under baseline and one under weighting (45 vs
42 total B277 visits). This is not evidence of improved capture coverage.

Mean measured seconds, including diagnostic snapshots:

| Search | Baseline | Weighted | Difference |
|---|---:|---:|---:|
| Non-root / 35 | 0.450 | 0.461 | +2.5% |
| Root / 100 | 0.992 | 1.050 | +5.9% |
| Root / 500 | 5.210 | 5.370 | +3.1% |

These are sequential single-machine matched-budget measurements, not isolated
backup timings or matched-wall-time playing-strength results. No paired full
games were run.

## Validation and conclusion

`cargo test` passes, including exact terminal passes, both perspective signs,
known-jigo handling, unknown rollouts, mandatory exploration, root-only costs,
ko integration and existing search controls. New tests cover bad-reply dilution,
replacement of stale child evidence, jigo weighting and the recorded g69 frontier.

Retain the replacement: it addresses the demonstrated discovered-capture
**backup dilution**. It does **not** solve candidate omission, and these results
do not establish a general eye-filling fix or a playing-strength gain. Candidate
availability and independent tactical/teacher validation remain open in
`docs/todo.md`; training was not resumed by this experiment.
