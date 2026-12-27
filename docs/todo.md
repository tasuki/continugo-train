# ContinuGo AI — Open work

Remove tasks when done. Favor changes that improve playing strength per hour.

- [ ] **Coarse input ablations:** Test which plane families can be dropped and whether group bridges help on both group-feature pairs.
- [ ] **Cell-centered raster:** Prototype `4N × 4N` for an `N × N` board: 5–10% fewer cells, nearly constant stone scale, and clean half- and quarter-resolution grids. Align the extractor, policy coordinates, and spatial targets. Benchmark full and half resolution against the current grid at equal move time.
- [ ] **Input v8 border ramps:** After the cell-centered raster, keep all four directional planes. Start each at 0 on the outermost cell and add 0.025 per cell inward, capped at 1 (40 steps in). Use the same ramps at fractional cell coordinates for the exact-move border fields.
- [ ] **Two-resolution trunk:** Keep a shallow detailed path for local geometry and run most of the network at lower resolution. Benchmark encoder latency on real positions first, then compare playing strength at equal move time with the current network. The [cg16 profile](history/2026-12-25-cg16-selfplay-encoder-profile.md) found GPU encoder work was the main cost on 13×13.
- [ ] Test whether training more on positions where search disagrees with the network improves play. Start with the same replay data, modestly upweight only the policy loss on positions with policy targets, and compare playing strength at equal training compute.
- [ ] Tune search widening: test 1.0, 2.0, 3.0, and 4.0 at both 100 and 500 simulations. Check whether search finds and follows critical replies, then compare playing strength and move time.
- [ ] Measure how often placements admitted late become some of the root’s most-visited moves. If they rarely do, test letting existing moves compete with new placements while retaining some forced exploration. [KataGo reference][kg-selection]

[kg-selection]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L702-L754

## Disposable cloud self-play

- [ ] Keep the game plan and results somewhere durable, outside the disposable workers. Make planned games independently claimable by model, settings, and seed. Use renewable claims so another worker can resume abandoned games; reject writes from expired claims and accept each finished game once. Start with one worker, but don't tie the design to SSH or a specific queue.
- [ ] Keep multiple games in flight per worker for inference batching. Refill slots as games finish from a shared pool instead of handing out fixed batches. Size the fleet to the remaining work and release surplus workers near the end of a generation or while the next model trains; don't generate extra games on the old model just to fill idle time.
- [ ] Save a valid unfinished SGF after every move, including search visits and policy-target flags. Upload snapshots asynchronously, skipping superseded snapshots if uploads fall behind. Commit snapshots atomically and keep them out of training. Resume from the latest committed SGF with the same model and settings, restoring the search and policy-sampling RNG state. Use the existing validation and adoption path for finished SGFs.
- [ ] Test with multiple workers: kill one mid-search and mid-upload, reassign its games, and verify that earlier moves and targets survive and late results can't overwrite or duplicate accepted games. Measure usable training positions per dollar, including restarts and idle time.

## Later: integration

- [ ] Run the ONNX model in the browser and verify it gives the same results.
- [ ] Get approval, then move reusable code into the main ContinuGo repository.
