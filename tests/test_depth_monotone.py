import pytest

from gars.importance import depth_monotone_importance


def test_depth_monotone_preserves_multiset_and_follows_increasing_trend() -> None:
    original = {0: 1.0, 1: 3.0, 2: 2.0, 3: 5.0}

    reassigned, direction = depth_monotone_importance(original)

    assert direction == "increasing_with_depth"
    assert reassigned == {0: 1.0, 1: 2.0, 2: 3.0, 3: 5.0}
    assert sorted(reassigned.values()) == sorted(original.values())


def test_depth_monotone_follows_decreasing_trend() -> None:
    original = {0: 5.0, 1: 4.0, 2: 4.5, 3: 1.0}

    reassigned, direction = depth_monotone_importance(original)

    assert direction == "decreasing_with_depth"
    assert reassigned == {0: 5.0, 1: 4.5, 2: 4.0, 3: 1.0}


def test_depth_monotone_rejects_negative_scores() -> None:
    with pytest.raises(ValueError):
        depth_monotone_importance({0: -1.0, 1: 2.0})
