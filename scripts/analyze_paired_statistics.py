"""Aggregate the budget sweep and run example-level paired tests.

For every budget fraction it reports mean ± sample SD of accuracy, macro-F1
and loss per policy, then compares a reference policy (default GARS) with
every other policy on the same validation examples:

* exact McNemar test per seed, with Holm adjustment across all comparator x
  seed tests within the fraction;
* a paired bootstrap 95% CI over validation examples for the accuracy
  difference and the per-example loss difference, pooled over seeds by
  resampling the same example indices for every seed.

Optional ``--external NAME:FRACTION:ROOT`` entries add models trained
separately (for example a small LoRA trained from scratch) whose
``ROOT/seed_<s>/validation_predictions.json`` is compared at that fraction.
These are validation-split diagnostics; they do not establish test-set
generalization.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from gars.diagnostics import descriptive_stats
from gars.stats import holm_bonferroni, mcnemar_exact, paired_bootstrap_mean_difference

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_fraction_label(name: str) -> float:
    if not name.startswith("frac_"):
        raise ValueError(f"Not a fraction directory: {name}")
    return float(name.removeprefix("frac_").replace("p", "."))


def load_sweep(sweep_root: Path) -> dict[float, dict[int, dict[str, dict[str, Any]]]]:
    """Return {fraction: {seed: {method: {"predictions": ..., "summary": ...}}}}."""
    sweep: dict[float, dict[int, dict[str, dict[str, Any]]]] = {}
    for fraction_dir in sorted(sweep_root.glob("frac_*")):
        fraction = parse_fraction_label(fraction_dir.name)
        for seed_dir in sorted(fraction_dir.glob("seed_*")):
            seed = int(seed_dir.name.removeprefix("seed_"))
            summary_path = seed_dir / "comparison_summary.json"
            if not summary_path.is_file():
                print(f"WARNING: incomplete cell skipped: {seed_dir}")
                continue
            summary = _load_json(summary_path)
            methods: dict[str, dict[str, Any]] = {}
            for prediction_path in sorted(seed_dir.glob("*/predictions.json")):
                method = prediction_path.parent.name
                policy_summary = summary["policies"].get(method, {})
                methods[method] = {
                    "predictions": _load_json(prediction_path),
                    "validation": policy_summary.get("validation"),
                    "achieved_parameters": policy_summary.get("achieved_parameters"),
                }
            sweep.setdefault(fraction, {})[seed] = methods
    if not sweep:
        raise FileNotFoundError(f"No frac_*/seed_* results under {sweep_root}.")
    return sweep


def add_external(
    sweep: dict[float, dict[int, dict[str, dict[str, Any]]]],
    spec: str,
) -> None:
    name, fraction_text, root_text = spec.split(":", 2)
    fraction = float(fraction_text)
    root = Path(root_text)
    matches = [f for f in sweep if abs(f - fraction) < 1e-9]
    if not matches:
        raise ValueError(f"External {name}: no sweep fraction {fraction}.")
    for seed, methods in sweep[matches[0]].items():
        path = root / f"seed_{seed}" / "validation_predictions.json"
        if not path.is_file():
            print(f"WARNING: external {name} has no predictions for seed {seed}: {path}")
            continue
        predictions = _load_json(path)
        metadata_path = root / f"seed_{seed}" / "run_metadata.json"
        metadata = _load_json(metadata_path) if metadata_path.is_file() else {}
        methods[name] = {
            "predictions": predictions,
            "validation": predictions.get("metrics"),
            "achieved_parameters": metadata.get("lora_A_B_factor_parameter_count"),
        }


def _check_alignment(methods: dict[str, dict[str, Any]], where: str) -> list[int]:
    labels = None
    for method, entry in methods.items():
        current = entry["predictions"]["labels"]
        if labels is None:
            labels = current
        elif current != labels:
            raise RuntimeError(f"Validation labels differ for {method} at {where}.")
    return labels or []


def analyze(
    sweep: dict[float, dict[int, dict[str, dict[str, Any]]]],
    reference: str,
    n_resamples: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {"reference": reference, "fractions": {}}
    study_p_values: dict[str, float] = {}
    for fraction in sorted(sweep, reverse=True):
        seeds = sorted(sweep[fraction])
        methods = sorted({m for s in seeds for m in sweep[fraction][s]})
        aggregate: dict[str, Any] = {}
        for method in methods:
            present = [s for s in seeds if method in sweep[fraction][s]]
            metric_rows = [sweep[fraction][s][method]["validation"] or {} for s in present]
            aggregate[method] = {
                "seeds": present,
                "achieved_parameters": sorted(
                    {sweep[fraction][s][method]["achieved_parameters"] for s in present} - {None}
                ),
                **{
                    key: descriptive_stats(
                        [float(row[key]) for row in metric_rows if key in row]
                    )
                    for key in ("accuracy", "macro_f1", "loss", "mean_example_loss")
                },
                # New records store the batch mean as "mean_batch_loss" and the
                # per-example mean as "loss"; older ones only have "loss", which
                # then holds the batch mean.
                "batch_mean_loss": descriptive_stats([
                    float(row["mean_batch_loss"] if "mean_batch_loss" in row else row["loss"])
                    for row in metric_rows
                    if "mean_batch_loss" in row or "loss" in row
                ]),
                # Recomputed from the saved per-example losses, so it is the
                # size-weighted mean even for runs whose "loss" field holds the
                # older unweighted mean of batch means.
                "per_example_loss": descriptive_stats([
                    float(np.mean(sweep[fraction][s][method]["predictions"]["example_loss"]))
                    for s in present
                    if "example_loss" in sweep[fraction][s][method]["predictions"]
                ]),
            }

        comparisons: dict[str, Any] = {}
        p_values: dict[str, float] = {}
        for comparator in methods:
            if comparator == reference:
                continue
            paired_seeds = [
                s for s in seeds
                if reference in sweep[fraction][s] and comparator in sweep[fraction][s]
            ]
            if not paired_seeds:
                continue
            per_seed = {}
            accuracy_diffs = []
            loss_diffs = []
            for seed in paired_seeds:
                cell = sweep[fraction][seed]
                _check_alignment(
                    {reference: cell[reference], comparator: cell[comparator]},
                    f"fraction {fraction} seed {seed}",
                )
                ref_pred = cell[reference]["predictions"]
                cmp_pred = cell[comparator]["predictions"]
                test = mcnemar_exact(ref_pred["correct"], cmp_pred["correct"])
                per_seed[str(seed)] = test
                p_values[f"{comparator}|{seed}"] = test["p_value_two_sided"]
                accuracy_diffs.append(
                    np.asarray(ref_pred["correct"], float) - np.asarray(cmp_pred["correct"], float)
                )
                loss_diffs.append(
                    np.asarray(ref_pred["example_loss"]) - np.asarray(cmp_pred["example_loss"])
                )
            comparisons[comparator] = {
                "seeds": paired_seeds,
                "mcnemar_by_seed": per_seed,
                "accuracy_difference_bootstrap": paired_bootstrap_mean_difference(
                    np.vstack(accuracy_diffs), n_resamples=n_resamples, seed=0
                ),
                "example_loss_difference_bootstrap": paired_bootstrap_mean_difference(
                    np.vstack(loss_diffs), n_resamples=n_resamples, seed=1
                ),
            }
        adjusted = holm_bonferroni(p_values)
        for key, value in adjusted.items():
            comparator, seed = key.split("|")
            comparisons[comparator]["mcnemar_by_seed"][seed]["holm_adjusted_p"] = value
            study_p_values[f"{fraction:.2f}|{key}"] = p_values[key]
        output["fractions"][f"{fraction:.2f}"] = {
            "aggregate": aggregate,
            "comparisons_vs_reference": comparisons,
        }
    # Study-wide family: every comparator x seed test at every budget.
    study_adjusted = holm_bonferroni(study_p_values)
    for key, value in study_adjusted.items():
        fraction_label, comparator, seed = key.split("|")
        block = output["fractions"][fraction_label]["comparisons_vs_reference"]
        block[comparator]["mcnemar_by_seed"][seed]["holm_adjusted_p_study"] = value
    output["n_mcnemar_tests_study"] = len(study_p_values)
    return output


def _fmt(stats: dict[str, Any], digits: int = 4) -> str:
    if not stats or stats.get("mean") is None:
        return "n/a"
    sd = stats.get("sample_std")
    text = f"{stats['mean']:.{digits}f}"
    return text + (f" ± {sd:.{digits}f}" if sd is not None else "")


def write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "paired_statistics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    reference = result["reference"]
    lines = ["# Budget sweep: aggregate metrics and paired tests", ""]
    with (output_dir / "budget_sweep_aggregate.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "fraction", "method", "n_seeds", "achieved_parameters",
            "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd",
            "loss_mean", "loss_sd", "batch_mean_loss_mean", "batch_mean_loss_sd",
        ])
        for fraction, block in result["fractions"].items():
            lines += [
                f"## Fraction kept: {fraction}",
                "",
                "| Method | A/B parameters | Accuracy | Macro-F1 | Loss (per example) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for method, agg in block["aggregate"].items():
                params = ", ".join(str(p) for p in agg["achieved_parameters"]) or "n/a"
                lines.append(
                    f"| {method} | {params} | {_fmt(agg['accuracy'])} | "
                    f"{_fmt(agg['macro_f1'])} | {_fmt(agg['per_example_loss'])} |"
                )
                writer.writerow([
                    fraction, method, agg["accuracy"]["n"], params,
                    agg["accuracy"]["mean"], agg["accuracy"]["sample_std"],
                    agg["macro_f1"]["mean"], agg["macro_f1"]["sample_std"],
                    agg["per_example_loss"]["mean"], agg["per_example_loss"]["sample_std"],
                    agg["batch_mean_loss"]["mean"], agg["batch_mean_loss"]["sample_std"],
                ])
            lines += [
                "",
                (
                    f"{reference} minus comparator. Differences and 95% CIs: paired bootstrap "
                    "over the validation examples: each example's difference is averaged over "
                    "seeds and the examples (277 on RTE) are resampled. McNemar: exact test run "
                    "separately for each seed (277 pairs), Holm-adjusted over all "
                    "comparator x seed tests at this fraction; per-seed values are listed "
                    "as seed:only-reference-correct/only-comparator-correct:Holm p. "
                    "Study-wide Holm p adjusts over all "
                    f"{result.get('n_mcnemar_tests_study', 'n/a')} tests at every fraction."
                ),
                "",
                (
                    "| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) "
                    "| Min Holm p | Min study-wide Holm p | Per-seed McNemar |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for comparator, comp in block["comparisons_vs_reference"].items():
                acc = comp["accuracy_difference_bootstrap"]
                loss = comp["example_loss_difference_bootstrap"]
                discordant = sum(t["n_discordant"] for t in comp["mcnemar_by_seed"].values())
                min_p = min(
                    t.get("holm_adjusted_p", t["p_value_two_sided"])
                    for t in comp["mcnemar_by_seed"].values()
                )
                min_p_study = min(
                    t.get("holm_adjusted_p_study", float("nan"))
                    for t in comp["mcnemar_by_seed"].values()
                )
                per_seed = "; ".join(
                    f"{seed}:{t['n_a_only_correct']}/{t['n_b_only_correct']}:"
                    f"{t.get('holm_adjusted_p', t['p_value_two_sided']):.3f}"
                    for seed, t in sorted(comp["mcnemar_by_seed"].items(), key=lambda kv: int(kv[0]))
                )
                lines.append(
                    f"| {comparator} | {acc['mean_difference']:+.4f} "
                    f"[{acc['ci_low']:+.4f}, {acc['ci_high']:+.4f}] | "
                    f"{loss['mean_difference']:+.5f} "
                    f"[{loss['ci_low']:+.5f}, {loss['ci_high']:+.5f}] | "
                    f"{discordant} | {min_p:.3f} | {min_p_study:.3f} | {per_seed} |"
                )
            lines.append("")
    (output_dir / "paired_statistics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_study_wide_holm(result, output_dir / "study_wide_holm.csv")


def write_study_wide_holm(result: dict[str, Any], path: Path) -> None:
    """One row per McNemar test, sorted by raw p-value, with both Holm adjustments."""
    rows = []
    for fraction, block in result["fractions"].items():
        for comparator, comp in block["comparisons_vs_reference"].items():
            for seed, t in comp["mcnemar_by_seed"].items():
                rows.append([
                    fraction, comparator, seed,
                    t["n_a_only_correct"], t["n_b_only_correct"],
                    t["p_value_two_sided"],
                    t.get("holm_adjusted_p"), t.get("holm_adjusted_p_study"),
                ])
    rows.sort(key=lambda row: row[5])
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "fraction", "comparator", "seed", "gars_only_correct",
            "comparator_only_correct", "p_raw", "holm_p_per_budget", "holm_p_study",
        ])
        for row in rows:
            writer.writerow(row[:5] + [f"{v:.6g}" if v is not None else "" for v in row[5:]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep-root", type=Path, default=PROJECT_ROOT / "results" / "v2_budget_sweep" / "rte"
    )
    parser.add_argument("--reference", default="gars")
    parser.add_argument("--external", action="append", default=[],
                        help="NAME:FRACTION:ROOT, e.g. small_lora_r19:0.60:results/v2_small_lora_rte_r19")
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    sweep = load_sweep(args.sweep_root)
    for spec in args.external:
        add_external(sweep, spec)
    result = analyze(sweep, args.reference, args.n_resamples)
    output_dir = args.output_dir or args.sweep_root / "analysis"
    write_outputs(result, output_dir)
    print((output_dir / "paired_statistics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
