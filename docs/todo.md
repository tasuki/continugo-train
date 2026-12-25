# ContinuGo AI — Open work

Remove tasks when done. Favor changes that improve playing strength per hour.

- [ ] **Two-resolution trunk:** Keep a shallow detailed path for local geometry and run most of the network at lower resolution. Benchmark encoder latency on real positions first, then compare playing strength at equal move time with the current network. The [cg16 profile](history/2026-12-25-cg16-selfplay-encoder-profile.md) found GPU encoder work was the main cost on 13×13.
- [ ] Test whether training more on positions where search disagrees with the network improves play. Start with the same replay data, modestly upweight only the policy loss on positions with policy targets, and compare playing strength at equal training compute.
- [ ] Tune search widening: test 1.0, 2.0, 3.0, and 4.0 at both 100 and 500 simulations. Check whether search finds and follows critical replies, then compare playing strength and move time.
- [ ] Measure how often placements admitted late become some of the root’s most-visited moves. If they rarely do, test letting existing moves compete with new placements while retaining some forced exploration. [KataGo reference][kg-selection]

[kg-selection]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L702-L754

## Later: integration

- [ ] Run the ONNX model in the browser and verify it gives the same results.
- [ ] Get approval, then move reusable code into the main ContinuGo repository.
