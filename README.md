# GARS: Gradient-Aware Per-Layer Adaptive Rank Scheduling (Phase 1)

Code, results and report for the IIT Madras M.Tech (Industrial AI) Phase 1 project.
GARS sets a per-layer LoRA rank threshold from training-time gradient scores and prunes
a trained adapter to a matched parameter budget. Phase 1 compares it with
uniform-local-energy and global-singular-value pruning on DeBERTa-v3 (base and large)
for GLUE RTE and MRPC, and adds a V2 budget sweep, signal-reliability analysis,
small-LoRA baselines and paired statistics.

## Layout

```text
src/gars/      Reusable implementation (spectral truncation, gradient importance,
               policies, export, evaluation, statistics, diagnostics)
experiments/   Parent-adapter training entry point
scripts/       Pruning, sweeps, analyses, benchmarks, figures, artifact bundles
configs/       Experiment configurations (V1 and V2)
tests/         Unit tests (run in CI on every push)
results/       Committed JSON/CSV/Markdown results for every reported run
docs/          Method spec, protocol, runbook, result write-ups, work log
literature/    Search protocol and log, paper matrix, reading notes
report/        IITM LaTeX report (thesis.tex -> thesis.pdf)
rebuttal/      Response to reviewer comments (rebuttal.tex -> rebuttal.pdf)
```

`docs/README.md` indexes the documentation. The report's Appendix A
(`report/2-mainmatter/appendices/appn-reproducibility.tex`) lists the scripts and
result files behind every reported number.

## Setup

Python 3.11 or 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"      # add ,notebooks for Jupyter
python -m pytest -q
```

Experiments were run on Apple Silicon (MPS, FP32). `bitsandbytes` is not a dependency.
`python scripts/check_environment.py` checks the PyTorch backend, and
`python scripts/smoke_lora.py` runs a one-step LoRA integration test on a tiny model
(not a research result).

## Reproducing the results

The commands, in order, are in the docs:

| Stage | Entry point | Details |
| --- | --- | --- |
| Train parent adapters, record block gradients | `experiments/train_parent_rte.py` | `docs/experiment_protocol_v1.md` |
| Matched-budget pruning (GARS vs. baselines) | `scripts/run_pruning_comparison.py` | `docs/experiment_protocol_v1.md` |
| beta sweep, cyclic-shift control | `scripts/run_gars_beta_sweep.py`, `scripts/run_gars_gradient_permutation.py` | `docs/gars_gradient_alignment_ablation.md` |
| Latency benchmark | `scripts/benchmark_inference_latency.py` | `docs/v1_latency_benchmark_results.md` |
| V2 budget sweep, signal reliability, small LoRA, paired statistics, EDA | `scripts/run_budget_sweep.py`, `scripts/analyze_signal_reliability.py`, `scripts/analyze_paired_statistics.py`, `scripts/eda_glue.py` | `docs/phase1_v2_runbook.md` |
| Report figures | `scripts/make_report_figures.py`, `scripts/make_v2_figures.py` | write to `report/figures/` |

`python scripts/smoke_v2_pipeline.py` runs the whole V2 pipeline offline on a tiny model
(about 90 s on CPU) as an integration check.

### Moving results off the experiment machine

The experiment machine cannot push to Git, so results travel as pasted text:

```bash
python scripts/export_artifact_bundle.py --list      # on the experiment machine
python scripts/export_artifact_bundle.py --part 1    # print each part in turn
python scripts/import_artifact_bundle.py pasted.txt --extract   # here
```

The importer verifies the checksum and writes only below `results/`.

## Building the report

```bash
cd report && latexmk -pdf thesis.tex
cd ../rebuttal && latexmk -pdf rebuttal.tex
```

LaTeX build files are git-ignored; the compiled `thesis.pdf` and `rebuttal.pdf` are
committed.

## Research integrity rules

1. Every experiment records config, code revision, seed, dataset split, software
   versions, logs and output metrics.
2. Pilot and smoke tests are kept separate from controlled experiments; smoke numbers
   are never reported.
3. Failed and incomplete runs are recorded, not silently discarded (see
   `docs/phase1_work_log.md`).
4. Compression and latency claims use physically truncated, reloaded adapters, never
   zeroed-but-unchanged tensors.
5. The sum-of-singular-values criterion is kept distinct from the squared
   singular-value (Frobenius-energy) criterion.
6. Model weights, tokenizer copies and credentials are never committed.
