# ContinuGo AI — Open work

Remove tasks when done. Favor changes that improve playing strength per hour.

## Training efficiency

- [ ] **Top priority:** Measure how the new three-move cap affects passing and playing strength. Separately, test pooling move visits by cell. [Background](../scratch/20261218-coarse-fine/README.md)
- [ ] Test endgame safeguards against filling your own eyes and playing self-capturing moves, without blocking useful captures. [KataGo reference][kg-ending]
- [ ] Measure how often games drag on after repeated passes. If it's common, test skipping moves in already settled areas. [KataGo reference][kg-ending]
- [ ] Test whether search explores more efficiently when it uses what it has learned about existing moves to decide when to try new ones. [KataGo reference][kg-selection]
- [ ] Test whether training more on positions where search disagrees with the network improves play.

[kg-ending]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchhelpers.cpp#L311-L435
[kg-selection]: https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L702-L754

## Architecture

- [ ] Test a network that combines a detailed board view with a cheaper, lower-resolution view. Compare strength and speed with the current network.

## Later, only if measurements justify it

- [ ] Find what's slowing down self-play before optimizing board features or network inference. Use the [pipeline diagnostics](current/profiling.md).
- [ ] Tune how many self-play games run together and how their network requests are batched.
- [ ] With approval to change the shared rules, test a shortcut for moves known to be legal and not capture. Use the full rules check when unsure.
- [ ] If the remaining move checks are still costly, test returning just the facts search needs without building a whole new board.
- [ ] Speed up training data loading if the trainer spends significant time waiting.
- [ ] Keep board data on the GPU if moving it back and forth is costly.
- [ ] Measure how fast and strong standalone rollouts are before adding them to training or ratings.

Time-box performance experiments. Keep changes only if they help end to end, and check whether they change game results.

## Later: integration

- [ ] Run the ONNX model in the browser and verify it gives the same results.
- [ ] Get approval, then move reusable code into the main ContinuGo repository.
