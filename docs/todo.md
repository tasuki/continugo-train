# ContinuGo AI — Open work

Remove tasks when done. Favor changes that improve playing strength per hour.

- [ ] Profile the current self-play and training pipeline with representative board sizes and search budgets. Use the [pipeline diagnostics](current/profiling.md) to decide whether any of the performance work below should move up.
- [ ] **Performance:** If profiling shows a bottleneck in inference batching, tune how many self-play games run together and how their requests are batched.
- [ ] **Performance:** Speed up training data loading if the trainer spends significant time waiting.
- [ ] **Performance:** If move checks are costly, get approval to change the shared rules, then test a shortcut for moves known to be legal and not capture. Use the full rules check when unsure.
- [ ] **Performance:** If the remaining move checks are still costly, test returning just the facts search needs without building a whole new board.
- [ ] **Performance:** Keep board data on the GPU if moving it back and forth is costly.
- [ ] Test whether training more on positions where search disagrees with the network improves play. Start with the same replay data, modestly upweight only the policy loss on positions with policy targets, and compare playing strength at equal training compute.
- [ ] Test a network that combines a detailed board view with a cheaper, lower-resolution view. Compare strength at equal move time with the current network.
- [ ] Tune search widening: test 1.0, 2.0, 3.0, and 4.0 at both 100 and 500 simulations. Check whether search finds and follows critical replies, then compare playing strength and move time.
- [ ] Measure how often placements admitted late become some of the root’s most-visited moves. If they rarely do, test letting existing moves compete with new placements while retaining some forced exploration. [KataGo reference][kg-selection]

[kg-selection]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L702-L754

## Later: integration

- [ ] Run the ONNX model in the browser and verify it gives the same results.
- [ ] Get approval, then move reusable code into the main ContinuGo repository.
