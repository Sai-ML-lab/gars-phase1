"""Checks on the budget-sweep statistics aggregator."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "analyze_paired_statistics",
    Path(__file__).resolve().parents[1] / "scripts" / "analyze_paired_statistics.py",
)
aps = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(aps)


def _entry(correct, validation):
    n = len(correct)
    return {
        "predictions": {
            "labels": [0] * n,
            "correct": list(correct),
            "example_loss": [0.5 - 0.1 * c for c in correct],
        },
        "validation": validation,
        "achieved_parameters": 10,
    }


def _sweep():
    rng = np.random.default_rng(0)
    sweep = {}
    for fraction in (0.6, 0.25):
        sweep[fraction] = {}
        for seed in (1, 2):
            ref = rng.integers(0, 2, 60)
            other = ref.copy()
            other[:12] = 0
            ref[:12] = 1
            sweep[fraction][seed] = {
                "gars": _entry(ref, {"accuracy": 0.8, "macro_f1": 0.8,
                                     "loss": 0.40, "mean_batch_loss": 0.42}),
                "uniform": _entry(other, {"accuracy": 0.7, "macro_f1": 0.7,
                                          "loss": 0.45}),
            }
    return sweep


def test_study_wide_holm_covers_every_budget() -> None:
    result = aps.analyze(_sweep(), reference="gars", n_resamples=200)
    assert result["n_mcnemar_tests_study"] == 4
    for block in result["fractions"].values():
        for test in block["comparisons_vs_reference"]["uniform"]["mcnemar_by_seed"].values():
            assert test["holm_adjusted_p_study"] >= test["holm_adjusted_p"] - 1e-12


def test_batch_mean_loss_prefers_mean_batch_loss_field() -> None:
    result = aps.analyze(_sweep(), reference="gars", n_resamples=200)
    aggregate = result["fractions"]["0.60"]["aggregate"]
    assert aggregate["gars"]["batch_mean_loss"]["mean"] == 0.42  # new-style record
    assert aggregate["uniform"]["batch_mean_loss"]["mean"] == 0.45  # old-style record


def test_write_outputs_writes_study_wide_csv(tmp_path) -> None:
    import csv

    result = aps.analyze(_sweep(), reference="gars", n_resamples=200)
    aps.write_outputs(result, tmp_path)
    rows = list(csv.DictReader((tmp_path / "study_wide_holm.csv").open()))
    assert len(rows) == result["n_mcnemar_tests_study"] == 4
    assert all(float(r["holm_p_study"]) >= float(r["holm_p_per_budget"]) - 1e-9 for r in rows)
    assert "study-wide" in (tmp_path / "paired_statistics.md").read_text()
