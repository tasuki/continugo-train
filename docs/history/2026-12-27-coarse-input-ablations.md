# What CG16 r35 relies on: coarse input ablations

2026-12-27 · `cg16-r0035` · schema 7 · frozen weights

**Keep history and bridges.** They were the least disruptive inputs to remove, but neither was free. Liberty footprints mattered most to r35’s move policy; per-group liberty area mattered most to its value, score, and ownership predictions. Training and validation ranked all ten ablations in exactly the same order by policy loss.

## Results

The bars show the **increase in joint policy cross-entropy on validation** relative to full-input r35. Each family drop zeros all planes in that family. The disc-only variants leave the group values on the member stones and remove only the bridges.

```mermaid
---
config:
  xyChart:
    width: 760
    height: 480
---
xychart-beta horizontal
    title "Frozen r35: validation policy loss increase"
    x-axis ["Liberty footprints", "Group liberty area", "Liberty centers", "Group size", "Stone occupancy", "Coarse borders", "Size discs only", "Area discs only", "Move history", "Both pairs discs only"]
    y-axis "Policy CE delta" 0 --> 6
    bar [5.7826, 4.3050, 3.6459, 2.6239, 1.9569, 1.5561, 0.1137, 0.0824, 0.0808, 0.0770]
```

All entries below are changes from the full-input control; positive is worse. The two policy columns are joint coarse-plus-exact CE. The other heads shown are on validation.

| Ablation | Train Δ policy CE | Val Δ policy CE | Val Δ value MSE | Val Δ score NLL | Val Δ ownership MSE |
|---|---:|---:|---:|---:|---:|
| Drop liberty footprints | +5.7744 | +5.7826 | +0.3675 | +1.0797 | +0.1793 |
| Drop group liberty area | +4.3571 | +4.3050 | +0.9961 | +5.3352 | +0.9160 |
| Drop liberty centers | +3.5045 | +3.6459 | +0.0044 | +0.0451 | +0.0086 |
| Drop group size | +2.7048 | +2.6239 | +0.3479 | +1.1834 | +0.1480 |
| Drop stone occupancy | +1.9299 | +1.9569 | +0.3056 | +4.6684 | +0.0463 |
| Drop coarse borders | +1.5164 | +1.5561 | +0.4171 | +2.4144 | +0.1252 |
| Size pair: discs only | +0.1081 | +0.1137 | +0.0237 | −0.1041 | +0.0027 |
| Liberty-area pair: discs only | +0.0785 | +0.0824 | +0.0096 | +0.0947 | +0.0045 |
| Drop move history | +0.0801 | +0.0808 | +0.0136 | +0.0361 | +0.0010 |
| Both group pairs: discs only | +0.0690 | +0.0770 | +0.0330 | −0.0954 | +0.0078 |

- **Footprints were most important to move selection.** Removing them took validation policy CE from 5.409 to 11.192; +4.281 of the +5.783 increase came from coarse CE. Liberty centers were also important for policy, but removing them changed value and ownership much less. The two spatial liberty maps are not interchangeable for frozen r35.
- **Group liberty area was most important to the other heads.** Removing it produced the largest increases in value MSE, score NLL, and ownership MSE on both splits. Keeping the two group-feature pairs also did not make physical occupancy redundant: removing occupancy alone cost +1.957 policy CE on validation.
- **History and bridges had small, measurable effects.** Dropping the three history planes cost +0.081 validation policy CE (paired 95% CI: +0.073 to +0.088). Removing bridges from both group pairs cost +0.077 (CI: +0.068 to +0.086), less than removing either set alone on either split. Almost all of the both-pairs penalty was in the coarse policy (+0.070 coarse vs. +0.007 exact CE).

## Why keep the bridges?

The disc-only planes still paint each member stone with its group’s size and liberty area. Together with antialiased occupancy, that gives the coarse encoder clues about connectivity, not an explicit adjacency graph. Two nearby groups can have the same encoded values without being connected. The size feature also flattens quickly: `log1p(min(size, 100)) / log(101)` separates 1 from 2 stones by about 0.088, but 90 from 91 by only 0.0024, and saturates at 100. A bridge provides a spatial connection cue even when the size values are indistinguishable.

The exact scorer also kept its candidate features, including how many friendly groups and stones a move connects. It can use those facts for candidates it sees; the coarse policy has to rank cells before that. An aggregate loss over the whole corpus could miss a larger effect on precisely the cuts and connections where the cue matters. We didn’t isolate those positions in this screen.

## Protocol and limits

- Recovered the exact **65,536 positions from r35’s training epoch** (7,388 games; 16,290 positions with policy targets) and the usual **14,280 validation positions** (153 held-out games; 3,546 with policy targets). Both cover the six supported board sizes. Every ablation used the same positions as the control within each split. We used original orientation, with no training-time D4 or BatchNorm updates. The full-input validation run reproduced the logged r35 losses.
- Compared the full 17-plane control with seven whole-family masks and three disc-only overlays (size, liberty area, or both). The overlays retained member discs, group scalars, and raster sampling; a bridged repaint was checked against cached stock group planes. The raster, global inputs, exact fields (including exact borders), legal mask, candidates, and labels were unchanged. Confidence intervals are paired by game.
- This was a **frozen sensitivity screen**, not a test of what the network could learn without an input. No training, strength matches, or inference savings were measured. No schema change follows from these results. If a drop is revisited, compare a model adapted without that input against a matched full-input control, then check playing strength before adopting it.

Local run: [`scratch/20261227-coarse-input-ablations/`](../../scratch/20261227-coarse-input-ablations/) · [Full charts and tables](../../scratch/20261227-coarse-input-ablations/results/summary.md) · [Train CSV](../../scratch/20261227-coarse-input-ablations/results/train.csv) · [Validation CSV](../../scratch/20261227-coarse-input-ablations/results/validation.csv)
