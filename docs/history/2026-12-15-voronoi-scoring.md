# Faster exact current-score calculation

The shared rules scorer in `../continugo/backend/rules/src/territory.rs` now
clips each Voronoi cell against Delaunay neighbors rather than every stone.
`delaunator` 1.1.0 provides triangulation; collinear sites use a sorted neighbor
chain. Scoring rules and public APIs are unchanged. This computes geometric
Voronoi area, not estimated final ownership or unconditional life.

## Paired scorer benchmark

Real cg15 19x19 positions, Intel i5-8400, Rust 1.99.1, release optimization,
single-threaded system allocator. Medians of five paired batches per position,
at least 200 ms per batch, alternating old/new order after warmups. Includes
all scoring work and allocation; excludes replay and neural execution.

| Stones | All-pairs before | Delaunay after | Speedup |
|---|---:|---:|---:|
| 10 | 0.00609 ms | 0.00470 ms | 1.30x |
| 50 | 0.24144 ms | 0.03897 ms | 6.20x |
| 100 | 1.01457 ms | 0.10160 ms | 9.99x |
| 200 | 3.74785 ms | 0.21636 ms | 17.32x |
| 254 | 5.66591 ms | 0.27052 ms | 20.94x |

The 200-stone position is cg15 round 12 game 60, ply 200; the 254-stone position
is round 6 game 33, ply 416. The latter is the peak simultaneous stone count
across all 142 cg15 19x19 games. These are isolated scorer timings, not measured
self-play speedups. No network input or training objective was changed.

## Validation and reproduction

Both scorers were compared on all 37,765 post-move positions in those games.
Maximum per-color area discrepancy was approximately `1.4e-9` coordinate-area
units (board area: 1,000,000); winners/draws all matched. Permanent unit tests
compare individual cell areas against all-pairs clipping on collinear,
cocircular, boundary, reversed-order and random inputs through 400 sites.
Shared backend-workspace and training-repository release test suites pass.

Harness, original scorer snapshot, input manifest, raw timing samples, source
hashes and reproduction commands:
`scratch/20261215-voronoi-scoring/README.md`.
