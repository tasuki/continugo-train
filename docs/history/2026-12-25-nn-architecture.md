# ContinuGo encoder architecture screen

2026-12-25 · CG16 iteration 21

[Interactive report](2026-12-25-nn-architecture/report.html) · [Architecture diagrams](2026-12-25-nn-architecture/architecture.html) · [Other engines](2026-12-25-nn-architecture/architecture-others.html) · [CG16 encoder profile](2026-12-25-cg16-selfplay-encoder-profile.md)

## Findings

- **The spatial split saved substantial encoder time.** Current → F was 30.27 → 15.93 ms at batch 32, a 47% latency reduction. G was fastest (13.79 ms), but dropping F’s last full-res residual block came with worse held-out policy CE through the late epochs. F is the speed–quality candidate, not an automatic promotion.
- **D is worth keeping in the shortlist.** Its nominal-board-grid trunk ran at 17.38 ms and had the best final held-out policy CE, value MSE and ownership MSE in this screen. The exact final checkpoints ran for different lengths; this is not evidence that D plays best. C’s bottlenecks reduced deployed size but ran slightly slower than B; E ran slightly slower than D and did not improve its final aggregate losses.
- **H did not show a clear one-hour advantage over F.** H (`8x96-half`) doubled the model size and took 20.00 ms per encoder batch, still about 34% less latency than Current. At the same epoch (11), H was slightly better across the four aggregate validation metrics but took 60.34 min vs. 47.62 min for F. By the end of the screen F finished 14 epochs to H’s 11, and F’s final losses were lower across those metrics. That does not settle whether H can play better with more training or at equal move time.
- **X (`10x128-half`) is deferred.** One 64-channel full-res block plus nine 128-channel half-res blocks; estimated 2.838M parameters, ~11.4 MB FP32 bundle and roughly 30 ms encoder latency. X was not implemented or benchmarked in the screen.

## Protocol

Current and A–H trained from random weights with fresh SGD, seed 20, using the same sample stream on the frozen CG16 iteration 21 window. Train sampling, D4 augmentation, batch size 64 and losses matched the production trainer: 65,536 sampled positions per epoch. Validation was exhaustive on the held-out games (20,406 positions rather than production’s downsampled 13,482). The clock included loading, training, validation and checkpointing; no epoch started at or after 60 minutes, and the final one finished normally. The published CG16 iteration 21 warm-start losses in the plots are context, not another from-scratch curve. No self-play or head-to-head strength games were part of the screen.

All nine models passed the production-batch training smoke test and eager/CPU ONNX parity on real positions for 9×9, 11×11, 13×13, 15×15, 17×17 and 19×19. Inference timing was warmed FP32 CUDA ONNX Runtime on a GTX 1080: real 13×13 positions at batch 32 (the production batch cap with 64 active games). Timing includes host transfers and excludes the scorer. GPU memory below is the sampled experiment-process peak; the GPU also served the desktop, and the sampler reported no competing CUDA compute process.

## Measured encoder cost

| Model   | Parameters | FP32 bundle MB | p50 ms | p95 ms | Training peak MiB | Inference peak MiB |
|---------|------------|----------------|--------|--------|-------------------|--------------------|
| Current | 635,335    | 2.563          | 30.27  | 30.61  | 7,054             | 410                |
| A       | 635,335    | 2.568          | 17.54  | 17.77  | 3,668             | 410                |
| B       | 635,335    | 2.568          | 20.11  | 20.45  | 4,240             | 410                |
| C       | 537,607    | 2.190          | 20.63  | 20.87  | 4,272             | 410                |
| D       | 635,335    | 2.574          | 17.38  | 17.64  | 3,844             | 410                |
| E       | 594,823    | 2.428          | 18.06  | 18.35  | 3,750             | 410                |
| F       | 635,335    | 2.568          | 15.93  | 16.18  | 3,360             | 410                |
| G       | 635,335    | 2.569          | 13.79  | 13.97  | 3,470             | 410                |
| H       | 1,305,095  | 5.246          | 20.00  | 20.23  | 4,100             | 414                |

## Held-out learning

Final completed checkpoints are shown at their actual elapsed time. All losses are unweighted and lower is better; Gaussian score NLL can be negative. Use the curves rather than small last-checkpoint differences to judge the learning trends.

| Model   | Epochs | Minutes | Policy CE | Value MSE | Score NLL | Ownership MSE |
|---------|--------|---------|-----------|-----------|-----------|---------------|
| Current | 11     | 65.94   | 7.6844    | 0.6939    | −1.4114   | 0.4569        |
| A       | 14     | 62.81   | 7.6136    | 0.7162    | −1.4471   | 0.4473        |
| B       | 13     | 60.48   | 7.6312    | 0.7031    | −1.4142   | 0.4490        |
| C       | 13     | 62.85   | 7.6683    | 0.7100    | −1.3873   | 0.4504        |
| D       | 14     | 62.11   | 7.6057    | 0.6809    | −1.4596   | 0.4369        |
| E       | 14     | 63.04   | 7.6169    | 0.7021    | −1.4443   | 0.4515        |
| F       | 14     | 60.61   | 7.6766    | 0.6994    | −1.4560   | 0.4384        |
| G       | 15     | 62.89   | 7.9131    | 0.6952    | −1.4323   | 0.4442        |
| H       | 11     | 60.34   | 7.7627    | 0.7086    | −1.4241   | 0.4423        |

The [interactive report](2026-12-25-nn-architecture/report.html) plots losses by elapsed time or epoch, with per-board-size and policy breakdown filters. Equal training time is the primary comparison; equal epochs compare learning per sampled position.

## Decision after CG16

Finish CG16 unchanged. Start with F as the lower-cost candidate, and test H at the same training budget before deciding. Play color-swapped pairs at equal move time over the production board-size mix and batching settings. Test both against the final CG16 champion as well as against each other; decide in advance what playing-strength gain would justify a switch. If H only wins at equal visits or the equal-time result is inconclusive, stick with F if it passes the CG16 check. If neither passes, keep Current. The 4 ms gap between F and H is encoder-only, not a measured whole-move penalty.

Local working data: `scratch/20261225-nn-architectures/` (frozen manifests, per-epoch and per-board-size CSVs, preflight measurements, resource logs and interactive report).
