import math

import numpy as np
import pytest

from gars.stats import holm_bonferroni, mcnemar_exact, paired_bootstrap_mean_difference


def test_mcnemar_counts_only_discordant_examples() -> None:
    a = [True, True, True, False, False, True]
    b = [True, False, False, False, True, True]

    result = mcnemar_exact(a, b)

    assert result["n_a_only_correct"] == 2
    assert result["n_b_only_correct"] == 1
    assert result["n_discordant"] == 3
    assert math.isclose(result["accuracy_difference_a_minus_b"], 1 / 6)
    assert math.isclose(result["p_value_two_sided"], 1.0)


def test_mcnemar_identical_predictions_give_p_one() -> None:
    result = mcnemar_exact([True, False, True], [True, False, True])

    assert result["n_discordant"] == 0
    assert result["p_value_two_sided"] == 1.0


def test_mcnemar_strong_one_sided_disagreement_is_significant() -> None:
    a = [True] * 20
    b = [False] * 20

    assert mcnemar_exact(a, b)["p_value_two_sided"] < 1e-5


def test_mcnemar_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])


def test_bootstrap_ci_contains_observed_mean_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    diffs = rng.normal(0.1, 1.0, size=200)

    first = paired_bootstrap_mean_difference(diffs, n_resamples=2000, seed=3)
    second = paired_bootstrap_mean_difference(diffs, n_resamples=2000, seed=3)

    assert first == second
    assert first["ci_low"] <= first["mean_difference"] <= first["ci_high"]
    assert math.isclose(first["mean_difference"], float(diffs.mean()))


def test_bootstrap_pools_seeds_with_shared_example_indices() -> None:
    diffs = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])

    result = paired_bootstrap_mean_difference(diffs, n_resamples=100, seed=0)

    assert result["n_seeds"] == 2
    assert result["n_examples"] == 3
    assert result["ci_low"] == result["ci_high"] == 2.0
    assert result["ci_excludes_zero"]


def test_bootstrap_zero_differences_do_not_exclude_zero() -> None:
    result = paired_bootstrap_mean_difference(np.zeros(50), n_resamples=100)

    assert not result["ci_excludes_zero"]
    assert result["bootstrap_fraction_at_or_below_zero"] == 1.0


def test_holm_adjustment_is_monotone_and_capped() -> None:
    adjusted = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})

    assert math.isclose(adjusted["a"], 0.03)
    assert math.isclose(adjusted["c"], 0.06)
    assert math.isclose(adjusted["b"], 0.06)
    assert holm_bonferroni({"x": 0.9, "y": 0.8})["x"] == 1.0
