# cg16 self-play and encoder profile — 2026-12-24–25

**Decision:** Prototype the two-resolution network next. Use **64 active games / batch cap 32 / 2 ms collection wait / six feature threads** as the follow-up baseline. This was subsequently adopted as the default for new jobs. The matched benchmark result is for 13×13 openings, not validation across all board sizes.

## Production timing: where the time goes

Recent uninterrupted cg16 iterations on the i5-8400 (six physical cores) and GTX 1080 (8 GiB):

| Board | Native moves/s | Loop self-play | Loop training |
|---|---:|---:|---:|
| 9×9 | 4.33–4.77 | 35–38 min | 6.7–6.8 min |
| 13×13 | 3.02–3.04 | 78 min | 6.7–6.8 min |
| 19×19 | 1.90 | 180 min | 6.7 min |

These are phase measurements, not matched comparisons across boards or weights. The loop's self-play phase includes sidecar work; native generation rates exclude it. On the cached production corpus, training waited about 13–17 s per epoch for the loader, around 4–5% of measured wait plus compute/transfer. Focus on self-play, not loader tuning.

## Controlled 13×13 openings

Fixed trained iteration-16 ONNX bundle, seed 20000, production mix of 100 simulations normally and 500 on a 25% chance, 24-move cap, sidecars off. All games reached the cap. The first, 64-game sweep raised throughput from **3.67 to about 4.0 moves/s** by going from 32 to 64 active games (about +9%). At either concurrency, four vs. six CPU feature threads changed throughput by less than 1%.

The matched wider-batch sweep used 128 total games per run and one scratch build that allowed the batch setting to use more than half the game slots. The 64/32 control retained the same effective batch limit as the normal scheduler.

| Active games / batch cap | Moves/s | Encoder mean / max batch | Mean queue ms/request | Peak process RSS | Sampled peak GPU memory |
|---|---:|---:|---:|---:|---:|
| 64 / 32 | 3.97 | 14.95 / 32 | 34.02 | 6.41 GiB | 1,108 MiB |
| 64 / 64 | 3.92 | 14.95 / 32 | 33.68 | 6.42 GiB | 1,108 MiB |
| 128 / 128 | 3.96 | 27.76 / 67 | 67.53 | 6.63 GiB | 1,381 MiB |
| 128 / 64 | 3.96 | 27.83 / 64 | 67.50 | 6.63 GiB | 1,380 MiB |

GPU samples are whole-card usage, including about 610 MiB at idle. Neither wider batches nor 128 active slots improved throughput. At 128 slots, batches grew and request queue time roughly doubled. The production batch guard was not changed by this experiment.

## Why the inference worker is busy

At 64/32, the instrumented normal scheduler matched the control's 3.97 moves/s. In 774.46 s of generation, the executor spent **9.37 s waiting for prepared batches**; the producer spent **330.39 s in the prepared-queue send**, mostly waiting for space. The ONNX encoder call accounted for **571.96 s** (74% of wall time); Rust-side encoder output validation, copies, and cache insertion took another **32.87 s**. Producer and executor clocks overlap and must not be added as wall-time shares. Coarse preparation wasn't routinely starving execution on this workload; that does not rule out CPU hotspots on larger or denser boards.

Removing the 2 ms collection wait dropped throughput from **3.97 to 3.86 moves/s** (−2.8%). Mean encoder batch fell from 14.93 to 13.50, and the number of encoder calls rose from 38,914 to 43,007 for nearly the same number of encoded positions. Both runs had zero sampled GPU thermal slowdown and no CPU thermal counter increments; GPU peak was 56°C, CPU peak 62°C. The 2 ms run averaged about 72% sampled GPU utilization, a measure of activity over time, not the fraction of peak compute achieved while kernels ran.

A later 4 ms check reused the 64-game, 24-move 64/32 control, matching the binary, model, and seeds. It went from **4.01 moves/s at 2 ms to 3.91 at 4 ms** (−2.5%) even as mean encoder batch grew from 13.82 to 14.78. Keep 2 ms.

The 128-game 2 ms diagnostic logged **580,838 encoded positions for 3,072 played moves** (189.1/move). The recorded budget split was 2,286 moves at 100 simulations and 786 at 500 (202.34 simulations budgeted per move). These counters describe different work; exact-state re-encodes were not measured. A cache-miss value query still runs the shared trunk, even when it skips the exact-move scorer.

## What the encoder spends time on

Replayed captured 13×13 coarse rasters and komi with the same FP32 CUDA ONNX Runtime 1.20.1/provider settings. Compared warm, matched inputs and checked numerical parity of every bound-I/O mode. This isolates the encoder, excluding search, feature preparation, the scorer, and Rust output handling.

| Batch | Normal host I/O (ms/call) | GPU-resident I/O (ms/call) |
|---:|---:|---:|
| 8 | 8.045 | 7.603 |
| 16 | 15.365 | 14.620 |
| 32 | 30.416 | 29.000 |

CUPTI at batch 16 measured **14.505 ms in GPU kernels** vs. **0.631 ms in host↔device copies** per normal call. cuDNN Winograd convolution was the largest kernel family (~6.74 ms), with further time in ReLU, additions, normalization, and reductions. GPU-resident I/O saved about 5% of isolated encoder time, not 5% of self-play. More cuDNN workspace and bias fusion yielded no meaningful speedup; exhaustive selection saved under 1% steady state, with a slower first call. The installed provider did not support the NHWC switch.

## Follow-up and evidence limits

The current eight-block, 64-channel trunk does most spatial work at 54×54 on 13×13. Keep a shallow detailed path and put most of the capacity on a lower-resolution grid, then fuse the paths for spatial predictions. Screen candidates with encoder latency on real inputs; compare trained candidates for **playing strength at equal move time**, not just throughput. This targets more capacity per unit of inference cost, not a smaller network for its own sake.

No active work is planned on GPU-resident board data, loader tuning, shared-rule move shortcuts, or another batching sweep. The GPU I/O experiment only measured encoder transfers, not every possible benefit of a GPU rewrite; the CPU results do not prove rules are cheap in every setting. Reopen those questions if profiling a changed workload puts them on the critical path. The matched diagnostics here are single-seed 13×13 openings, not full-game strength or matched 9×9/19×19 evidence.

Raw logs, SGFs, scripts, hashes, scratch build patches and replay traces: `scratch/20261224-selfplay-profile/` (local, untracked). See the [profiling guide](../current/profiling.md) for timer definitions.
