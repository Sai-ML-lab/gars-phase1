# Documentation index

## Method and protocol

- `gars_v1_method_spec.md`: frozen mathematical and implementation specification of GARS V1.
- `experiment_protocol_v1.md`: V1 protocol (training, pruning, controls, latency, MRPC and large-model replications).
- `gars_gradient_alignment_ablation.md`: design of the cyclic gradient-to-layer alignment control.
- `phase1_v2_runbook.md`: V2 commands (budget sweep, signal reliability, small LoRA, paired statistics, EDA).

## Results

- `v1_seeded_results.md`: DeBERTa-v3-base / RTE, three seeds.
- `v1_mrpc_seeded_results.md`, `v1_mrpc_temporal_mechanism_results.md`: DeBERTa-v3-base / MRPC.
- `v1_deberta_large_seeded_results.md`, `v1_deberta_large_temporal_gradient_results.md`: DeBERTa-v3-large / RTE.
- `v1_latency_benchmark_results.md`: merged and unmerged inference latency.
- `v2_results_summary.md`: V2 results.
- `phase1_cross_experiment_synthesis.md`: what the experiments show together.

## History

- `phase1_work_log.md`: dated log of every run, failure and fix. It names files as they
  were at the time, including some that were later removed or moved to `archive/`.
- `archive/`: superseded planning notes, kept for provenance.
