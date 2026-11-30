# Phase 1 V2 results: budget sweep, signal reliability, small-LoRA baseline, EDA

**Setup:** DeBERTa-v3-base / GLUE RTE, the frozen V1 rank-32 parents (seeds 42, 123, 999),
277 validation examples (one example = 0.36 accuracy points). Sweep tau bounds [0.30, 0.99].
Commands: `docs/phase1_v2_runbook.md`. Figures: `report/figures/` (from `scripts/make_v2_figures.py`).

**Provenance:** the runs were executed on the student's machine. The summary files in
`results/v2_*` and `results/eda/` were transcribed from the console output pasted on
29 November 2026; per-seed JSON files and per-example predictions remain on that machine.

## 1. Pruning keeps accuracy down to 10% of the adapter, for every policy

| A/B kept | Parameters | GARS acc. | Uniform | Global | Depth-only | Activation | Parent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60% | 708,096 | 83.15 | 83.15 | 83.03 | 83.15 | 83.03 | 83.15 |
| 40% | 471,552 | 83.03 | 83.03 | 83.03 | 82.91 | 82.91 | 83.15 |
| 25% | 294,912 | 82.91 | 82.67 | 82.91 | 82.79 | 82.79 | 83.15 |
| 15% | 176,640 | 82.91 | 82.91 | 82.67 | 82.79 | 82.67 | 83.15 |
| 10% | 118,272 | 83.03 | 83.27 | 82.67 | 83.15 | 82.67 | 83.15 |

Mean accuracy (%) over three seeds; seed SD is 0.6–1.5 points. No pruned policy loses more
than 0.5 points against the parent at any budget, so a 90% cut in LoRA A/B parameters meets
the proposal's deliverable (at least 40% reduction, at most one point lost) on this task.

No policy separates from any other: every GARS-versus-comparator McNemar test has a
Holm-adjusted p of 1.000, and at most 25 of 831 paired predictions disagree. Loss differences
are small and change sign with budget. GARS has lower loss than uniform at 60%
(−0.0032, 95% CI [−0.0054, −0.0010]) and than activation-guided at 10% (−0.0058,
[−0.0099, −0.0018]), but higher loss than uniform (+0.0073, [+0.0005, +0.0146]) and global
(+0.0065, [+0.0017, +0.0114]) at 15%. These are single CIs out of 25 comparisons and should
not be read as a consistent advantage either way.

**The depth-only control behaves like GARS.** It disagrees with GARS on 0–3 of 831 paired
predictions at every budget, and its loss is within 0.0016. Reordering the observed gradient
scores so that they only follow depth gives essentially the GARS allocation.

## 2. Train-then-prune clearly beats training a small adapter

| Model | Parameters | Accuracy (%) | GARS − model, accuracy [95% CI] | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Small LoRA r19 from scratch | 700,416 | 81.47 ± 1.63 | +1.68 [+0.12, +3.37] | 1.000 |
| GARS at 60% | 708,096 | 83.15 ± 1.27 | | |
| Small LoRA r8 from scratch | 294,912 | 76.53 ± 0.63 | +6.38 [+3.25, +9.51] | 0.017 |
| GARS at 25% | 294,912 | 82.91 ± 1.10 | | |

At the same parameter count, a rank-8 adapter trained directly loses 6.4 points; the pruned
rank-32 adapter loses 0.2. Caveat: the small adapters reused the rank-32 learning rate,
epochs and alpha/r ratio; they were not tuned separately.

## 3. Layer-importance signals find the last block and little else

| Signal | Spearman rho with ablation importance | Partial rho, depth controlled |
| --- | ---: | ---: |
| Gradient norm | +0.14 ± 0.12 | +0.15 ± 0.25 |
| Adapter output norm | +0.13 ± 0.17 | +0.09 ± 0.16 |
| Projection input norm | −0.01 ± 0.34 | −0.01 ± 0.35 |
| Spectral entropy | −0.18 ± 0.17 | −0.24 ± 0.16 |
| Spectral flatness | −0.11 ± 0.19 | −0.09 ± 0.17 |
| Depth | +0.09 ± 0.17 | |

Removing block 11's adapter raises validation loss by 0.21–0.54; removing any other block
changes it by less than 0.09, and by at most ±0.031 for blocks 0–8, with some removals
lowering loss. Every signal ranks block 11 first (highest gradient and adapter-output norm,
lowest entropy) in all three seeds. Among blocks 0–10 no signal ranks importance: per-seed
rho for the gradient is +0.05, −0.26 and −0.14. The ablation profile itself agrees only
moderately across seeds (mean pairwise rho 0.35 ± 0.33). The gradient profile correlates
0.91 with depth.

## 4. Data

RTE: 2,490 train / 277 validation, balanced (50.2% / 52.7% entailment), median 53 tokens per
pair, one training pair (0.04%) truncated at 256. MRPC: 3,668 / 408, imbalanced (67.4% /
68.4% equivalent), so macro-F1 is reported alongside accuracy; no truncation. No exact
train/validation duplicate pairs in either task.

## What this means for the thesis

1. The compression claim is strong and policy-independent: a rank-32 adapter can be cut to
   10% of its A/B parameters after training with no meaningful accuracy loss, and doing so
   beats training a small adapter of the same size.
2. The GARS-specific claim is not supported on RTE: gradient conditioning neither helps nor
   hurts, and what it contributes is mostly a depth trend.
3. The reason is visible in the signal study: adapter importance on RTE is concentrated in
   the final block, which every signal finds, while the rest of the network is nearly
   interchangeable. A gradient-guided allocator has little to choose between.
4. This answers the proposal's own question ("when should gradient dynamics guide LoRA
   pruning?") for this setting: not when importance is this concentrated and the budget is
   this loose relative to the adapter's effective rank.

## Limitations

Validation split only; one task and one model scale in V2; three seeds; 12 blocks per seed;
small adapters not separately tuned; tau bounds widened from V1 for the sweep.
