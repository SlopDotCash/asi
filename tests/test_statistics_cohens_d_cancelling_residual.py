"""Cohen's d must keep a small residual beside cancelling large values."""

import pytest

from alberta_framework.utils.statistics import cohens_d, ttest_comparison

pytestmark = pytest.mark.unit


def test_cohens_d_keeps_cancelling_residual() -> None:
    # The exact mean of the first group is 1/3, so d is a representable
    # subnormal rather than zero.
    result = cohens_d([1e308, 1.0, -1e308], [0.0, 0.0])
    assert result != 0.0
    assert result == pytest.approx(4.08248290463863e-309, rel=1e-12)


def test_paired_effect_size_keeps_cancelling_residual() -> None:
    result = ttest_comparison([1e308, 1.0, -1e308], [0.0, 0.0, 0.0], paired=True)
    assert result.effect_size != 0.0
    assert result.effect_size == pytest.approx(3.33333333333333e-309, rel=1e-12)


def test_ordinary_cohens_d_unchanged() -> None:
    assert cohens_d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0
    assert cohens_d([2.0, 3.0, 4.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
