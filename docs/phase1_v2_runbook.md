# Phase 1 V2 runbook: budget sweep, signal reliability, paired statistics, EDA

**Status:** all V2 runs completed; results are under `results/v2_*` and summarised in
`docs/v2_results_summary.md`. Everything below reuses the
frozen V1 DeBERTa-v3-base / GLUE RTE parents (seeds 42, 123, 999) and writes to new
`results/v2_*` folders, so no reported V1 result is overwritten.

Every script was exercised end to end on a tiny offline model
(`python scripts/smoke_v2_pipeline.py`, about 90 s on CPU). Those smoke numbers are
meaningless and must not be reported.

## Why these experiments

| Step | Question | Retrains? |
| --- | --- | --- |
| 1 Signal reliability | Does each layer's gradient score agree with how much validation loss rises when that layer's LoRA update is removed? How do activation norms, spectral entropy/flatness and depth compare? | No |
| 2 Budget sweep | Do GARS, uniform, global and the two controls diverge once pruning removes 60–90% of the A/B parameters? | No |
| 3 Small LoRA from scratch | Is train-then-prune better than training a smaller adapter of the same size? | Yes (6 short runs) |
| 4 Paired statistics | Are any differences larger than chance on the same 277 validation examples? | No |
| 5 EDA | Dataset sizes, label balance, token lengths, truncation, overlap, leakage | No |

The two new controls use the unchanged GARS threshold mapper and budget calibration with
a different layer score:

- `depth_monotone_gars`: the observed gradient scores reassigned so they rise or fall
  monotonically with depth (direction from the sign of their depth correlation). Same
  score multiset as GARS; only the depth trend survives. If it matches GARS, the
  gradient signal is acting as a depth prior.
- `activation_gars`: the adapter-output activation norm per block, captured on the
  training split.

## Commands (run from the repo root, venv active)

```bash
git pull && python -m pip install -e ".[dev]"
python -m pytest -q            # expect all tests to pass (1 opt-in smoke test skipped)
```

### 1. Signal reliability and activation capture (about 15–25 min, estimate)

```bash
python scripts/analyze_signal_reliability.py \
  --config configs/v1_deberta_rte.json \
  --parent-root results/v1_parent_rte \
  --output-root results/v2_signal_reliability/rte
```

Writes `seed_*/activation_importance.json` (needed by step 2),
`seed_*/signal_reliability.json`, `summary.json` and `summary.md`.

### 2. Budget sweep (about 2–3 h, estimate)

Check every budget is reachable first. This loads no model and takes seconds:

```bash
python scripts/run_budget_sweep.py --dry-run
```

Then run it (defaults: fractions 0.60 0.40 0.25 0.15 0.10, all five policies, tau bounds
[0.30, 0.99], parent re-evaluated in each cell for paired tests):

```bash
python scripts/run_budget_sweep.py
```

If the dry run reports a target outside the reachable range, widen the bound it names
(for example `--tau-min 0.20` or `--tau-max 0.999`) and record the change. Use the same
bounds for every fraction. `--skip-existing` resumes after an interruption.

Note on bounds: V1 used [0.80, 0.99]. A uniform threshold of 0.80 cannot reach the
tighter budgets, so the sweep uses one wider lower bound for all fractions. The 0.60
point is therefore re-run under the sweep bounds; report it next to, not instead of, the
frozen V1 result.

### 3. Small LoRA trained from scratch (about 1–2 h, estimate)

```bash
python experiments/train_parent_rte.py --config configs/v2_deberta_rte_small_lora_r19.json \
  --output-root results/v2_small_lora_rte_r19
python experiments/train_parent_rte.py --config configs/v2_deberta_rte_small_lora_r8.json \
  --output-root results/v2_small_lora_rte_r8
```

Rank 19 gives 700,416 A/B parameters against the 0.60 target of 707,789 (1.0% fewer);
rank 8 gives exactly the 0.25 target of 294,912. `alpha = 2 × rank` keeps the parent's
LoRA scaling of 2.0. The trainer now also writes `validation_predictions.json`.

### 4. Paired statistics (about 1 min)

```bash
python scripts/analyze_paired_statistics.py \
  --sweep-root results/v2_budget_sweep/rte \
  --external small_lora_r19:0.60:results/v2_small_lora_rte_r19 \
  --external small_lora_r8:0.25:results/v2_small_lora_rte_r8
```

Writes `results/v2_budget_sweep/rte/analysis/paired_statistics.{json,md}` and
`budget_sweep_aggregate.csv` (the input for the budget-curve figure). GARS is the
reference; use `--reference uniform_local_energy` for other contrasts.

### 5. EDA (about 2 min)

```bash
python scripts/eda_glue.py --tasks rte mrpc
```

Writes `results/eda/eda_summary.{json,md}` and vector PDFs in `figures/eda/`.

## What to commit afterwards

Commit the JSON, markdown, CSV, `predictions.json` files and PDF figures. Exported
adapter weights and small-LoRA adapters are git-ignored.

## Interpretation boundaries

- All metrics are on the GLUE validation split (277 RTE examples; one example is
  0.36 accuracy points). Nothing here is a test-set result.
- The ablation reference also uses the validation split; it is a diagnostic and is
  never used to choose an allocation, beta or bound.
- Signal correlations use 12 blocks per seed and three seeds: descriptive only.
- McNemar p-values are Holm-adjusted across comparators × seeds within each fraction.
  The bootstrap CI pools seeds by resampling the same example indices for each seed.
- A null result at every budget is reportable. It supports the proposal's stated risk
  that gradient magnitude can be an unreliable capacity signal.
