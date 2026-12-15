# Bounded static and dynamic score utility

User-approved replacement for the unbounded linear score objective. Final choice
is KataGo's configuration-loading defaults, **1.0 outcome / 0.1 static / 0.3
dynamic**, not the earlier scratch illustrations' .5/.25/.25 or .5/.2/.3 mixes.
This changes the search objective, not the model architecture or training losses.

## Objective

For net score S in board points, `F(S,c,h)=(2/pi)*atan((S-c)/h)`:

```
U = 1.0 * outcome
  + 0.1 * E[F(S, 0, 2*sqrt(board area))]
  + 0.3 * E[F(S, root_center, .75*sqrt(board area))]
```

The dynamic center is the root expected score nudged 20% toward zero, with
maximum displacement `.75*sqrt(board area)`. One Black-relative center is shared
throughout a fresh search; side-to-move score and center flip together. There is
no tree reuse. Neural rollout mode uses the root critic for the reference only;
unguided search without a critic uses zero. Neural means/standard deviations
convert from board-area units to points; existing komi adjustment is not repeated.

Gaussian expectations use the pinned KataGo table-construction convention:
symmetric ±5 sigma with 0.1-sigma steps. This is numerical quadrature, not exact
integration, and does not copy its table interpolation. Exact terminals use zero
uncertainty. Our mean of transformed simulation returns remains unchanged;
KataGo's moment-based utility reconstruction and value-weighted backups are not
part of this change.

Jigo remains an outcome loss for both sides, with the shared outcome-factor
penalty preserved during backups. Root useless-move geometry, ownership threshold,
cleanup exemption and maximum point deduction remain unchanged. Deductions now
convert through expected score utility differences at the root prediction,
holding center and uncertainty fixed; they do not alter outcome or backups.

## Configuration and provenance

`--score-weight` is removed, not silently mapped to a new meaning. Replacements:

- `--win-loss-utility-factor 1.0`
- `--static-score-utility-factor 0.1`
- `--dynamic-score-utility-factor 0.3`
- `--dynamic-score-center-zero-weight 0.2`
- `--dynamic-score-center-scale 0.75`

Native defaults and Python workflow defaults agree. Rating protocol v4 records
these fields; v1–v3 metadata and pre-change CSV headers remain readable. Historical
linear head diagnostics retain their old interpretation when recorded metadata
contains `score_weight`. Do not resume a frozen campaign with replaced binaries;
use a new fork or explicitly recorded migration.

## Evidence and limits

Curve discussion: `scratch/20261214-eye-filling-investigation/bounded-utility/README.html`.
Pinned upstream: KataGo `3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9`,
`cpp/program/setup.cpp` L589–610, `cpp/search/searchhelpers.cpp` L273–302,
`cpp/search/search.cpp` L1227–1255, and `cpp/neuralnet/nninputs.cpp` score-value code.

Native unit/integration and targeted Python tests cover defaults, perspective
flips, common centers, terminal/rollout utility, uncertainty integration, penalty
conversion, protocol compatibility and seeded inference diagnostics. The dense
Gaussian comparison explicitly allows finite quadrature error.

No training campaign was started, and no playing-strength improvement is claimed.
Boundedness limits extreme-score leverage; dynamic utility still rewards gaining
points while ahead. Candidate omission and dilution by bad opponent replies
remain separate TODOs.
