"""Paired statistical comparisons for matched-budget pruning policies.

All tests here compare two policies evaluated on the *same* validation
examples from the *same* parent adapter. They are example-level tests: they
quantify whether the observed per-example disagreement is larger than chance
for this validation split, not whether the result generalizes to new tasks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired correctness indicators.

    ``n_a_only`` counts examples that policy A classified correctly and policy B
    did not; ``n_b_only`` counts the reverse. With no discordant examples the
    two classifiers are indistinguishable on this split and the p-value is 1.
    """
    a = np.asarray(correct_a, dtype=bool).reshape(-1)
    b = np.asarray(correct_b, dtype=bool).reshape(-1)
    if a.size != b.size:
        raise ValueError("McNemar inputs must have equal lengths.")
    if a.size == 0:
        raise ValueError("McNemar inputs must not be empty.")
    n_a_only = int(np.sum(a & ~b))
    n_b_only = int(np.sum(~a & b))
    discordant = n_a_only + n_b_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(n_a_only, discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "n_examples": int(a.size),
        "n_a_only_correct": n_a_only,
        "n_b_only_correct": n_b_only,
        "n_discordant": discordant,
        "accuracy_difference_a_minus_b": (n_a_only - n_b_only) / a.size,
        "p_value_two_sided": p_value,
    }


def paired_bootstrap_mean_difference(
    differences: Sequence[float] | Sequence[Sequence[float]],
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentile bootstrap CI for a mean paired difference over examples.

    ``differences`` is either a 1-D vector (one parent seed) or a 2-D array of
    shape (n_seeds, n_examples). In the 2-D case the same resampled example
    indices are applied to every seed, so the interval reflects uncertainty
    over validation examples while keeping each example's seed results paired.
    The statistic is the mean over seeds and examples.
    """
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("differences must be a non-empty 1-D or 2-D array.")
    if not np.isfinite(values).all():
        raise ValueError("differences must be finite.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    n_examples = values.shape[1]
    per_example = values.mean(axis=0)
    observed = float(per_example.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_examples, size=(n_resamples, n_examples))
    resampled = per_example[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(resampled, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n_seeds": int(values.shape[0]),
        "n_examples": int(n_examples),
        "mean_difference": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "confidence": confidence,
        "n_resamples": int(n_resamples),
        "bootstrap_fraction_at_or_below_zero": float(np.mean(resampled <= 0.0)),
        "ci_excludes_zero": bool(low > 0.0 or high < 0.0),
    }


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family of hypotheses."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    total = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, (name, value) in enumerate(items):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid p-value for {name}: {value}.")
        running = max(running, min(1.0, (total - index) * value))
        adjusted[name] = running
    return adjusted
