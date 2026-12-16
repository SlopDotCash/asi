"""Subnormal summary quantiles must round to the exact interpolated value."""

import pytest

from alberta_framework.utils.statistics import compute_statistics

pytestmark = pytest.mark.unit

SMALLEST_SUBNORMAL = 5e-324


def test_median_between_two_smallest_subnormals_rounds_to_even() -> None:
    unit = SMALLEST_SUBNORMAL
    summary = compute_statistics([unit, 2.0 * unit])
    # The exact median is 1.5 units, which ties-to-even at 2 units; the
    # compensated mean of the same two values already reports 2 units.
    assert summary.median == 2.0 * unit
    assert summary.median == summary.mean


def test_median_across_zero_at_subnormal_scale() -> None:
    unit = SMALLEST_SUBNORMAL
    summary = compute_statistics([-unit, 2.0 * unit])
    # The exact median is 0.5 units, which ties-to-even at zero.
    assert summary.median == 0.0


def test_ordinary_quantiles_unchanged() -> None:
    summary = compute_statistics([1.0, 2.0, 3.0, 4.0])
    assert summary.median == 2.5
    assert summary.iqr == 1.5
