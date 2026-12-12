"""Hostile-input validation for across-seed spread."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_campaign_tools import across_seed_spread


@pytest.mark.parametrize(
    "values",
    [
        {1.0: 9, 2.0: 9},
        "12",
        [[1.0, 2.0], [3.0, 4.0]],
        [True, False],
        [10**400, 1.0],
        [1.0, float("nan")],
        np.asarray([[1.0, 2.0]]),
        np.asarray([True, False]),
        None,
    ],
)
def test_across_seed_spread_rejects_hostile_values(values) -> None:
    with pytest.raises(ValueError, match="values must"):
        across_seed_spread(values)


def test_across_seed_spread_recovers_float64_extreme_spread() -> None:
    spread = across_seed_spread([1e308, -1e308])
    assert spread == pytest.approx(math.sqrt(2.0) * 1e308)


def test_across_seed_spread_valid_inputs_unchanged() -> None:
    assert across_seed_spread([]) == 0.0
    assert across_seed_spread([5.0]) == 0.0
    assert across_seed_spread([1.0, 3.0]) == pytest.approx(math.sqrt(2.0))
    assert across_seed_spread(np.asarray([1.0, 3.0])) == pytest.approx(math.sqrt(2.0))
