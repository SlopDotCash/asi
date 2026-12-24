"""Effect sizes must be invariant to common changes of metric units and origin."""

import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest

from alberta_framework.utils.statistics import (
    cohens_d,
    ttest_comparison,
    wilcoxon_comparison,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("scale", [1.0, 1.0e200, 1.0e-200, 1.0e307])
def test_cohens_d_preserves_known_effect_across_metric_units(scale: float) -> None:
    # Means differ by one and both sample variances are four: d = 1 / 2.
    a = np.asarray([2.0, 4.0, 6.0]) * scale
    b = np.asarray([1.0, 3.0, 5.0]) * scale
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cohens_d(a, b) == pytest.approx(0.5)
        assert cohens_d(b, a) == pytest.approx(-0.5)


@pytest.mark.parametrize("offset", [1e16, -1e16])
@pytest.mark.parametrize(
    ("residuals_a", "residuals_b", "expected"),
    [
        ([0.0, 2.0, 4.0], [2.0, 4.0, 6.0], -1.0),
        ([0.0, 0.0, 2.0], [0.0, 2.0, 2.0], -1.0 / np.sqrt(3.0)),
    ],
)
def test_cohens_d_preserves_effect_after_exact_translation(
    offset: float, residuals_a: list[float], residuals_b: list[float], expected: float
) -> None:
    a = offset + np.asarray(residuals_a)
    b = offset + np.asarray(residuals_b)
    np.testing.assert_array_equal(a - offset, residuals_a)
    np.testing.assert_array_equal(b - offset, residuals_b)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = cohens_d(a, b)
        assert actual == pytest.approx(expected, rel=1e-14, abs=0.0)
        assert cohens_d(a[::-1], b[::-1]) == actual
        assert cohens_d(b, a) == -actual


@pytest.mark.parametrize("offset", [16 * np.nextafter(0.0, 1.0), 2.0**1023])
def test_cohens_d_preserves_offset_effect_with_constant_group(offset: float) -> None:
    step = np.spacing(offset)
    a = np.full(3, offset)
    b = offset + step * np.asarray([0.0, 1.0, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cohens_d(a, b) == pytest.approx(-np.sqrt(2.0), rel=1e-14, abs=0.0)


@pytest.mark.parametrize("scale", [1.0e200, 1.0e-200])
def test_cohens_d_preserves_singleton_group_effect(scale: float) -> None:
    # Only the two-element group contributes variance: pooled SD = sqrt(0.5).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cohens_d([scale], [2.0 * scale, 3.0 * scale]) == pytest.approx(
            -1.5 / np.sqrt(0.5)
        )


def test_wilcoxon_effect_size_matches_rescaled_metric() -> None:
    a = np.asarray([2.0, 4.0, 6.0, 9.0])
    b = np.asarray([1.0, 3.0, 5.0, 7.0])
    expected = wilcoxon_comparison(a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = wilcoxon_comparison(a * 1.0e200, b * 1.0e200)
    assert actual.statistic == expected.statistic
    assert actual.p_value == expected.p_value
    assert actual.significant == expected.significant
    assert actual.effect_size == pytest.approx(expected.effect_size)


def test_cohens_d_retains_spread_of_smaller_group() -> None:
    # A constant large group has no spread; the other group's SD is one.
    # The pooled SD is sqrt(1/2), so the result still fits float64.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cohens_d([1.0e308] * 3, [1.0, 2.0, 3.0]) == pytest.approx(
            1.0e308 / np.sqrt(0.5)
        )


@pytest.mark.parametrize("common_scale", [1.0, 1e-6])
def test_separately_scaled_groups_match_exact_pooled_effect(common_scale: float) -> None:
    a = np.asarray([2.0, 4.0, 6.0]) * 1e300 * common_scale
    b = np.asarray([1.0, 3.0, 5.0]) * 1e-300 * common_scale
    # Independent group scaling changes d; only a COMMON unit multiplier is
    # an invariance. Compute the pooled formula from the actual input floats.
    with localcontext() as context:
        context.prec = 1400
        exact_a = [Decimal.from_float(float(value)) for value in a]
        exact_b = [Decimal.from_float(float(value)) for value in b]
        mean_a = sum(exact_a) / 3
        mean_b = sum(exact_b) / 3
        variance_a = sum((value - mean_a) ** 2 for value in exact_a) / 2
        variance_b = sum((value - mean_b) ** 2 for value in exact_b) / 2
        expected = float((mean_a - mean_b) / ((variance_a + variance_b) / 2).sqrt())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = cohens_d(a, b)
    assert actual == pytest.approx(expected, rel=1e-14, abs=0.0)
    assert actual == pytest.approx(2.0 * np.sqrt(2.0), rel=1e-14, abs=0.0)


def test_cohens_d_preserves_clustered_spread_beside_zero_group() -> None:
    # One group clusters beside 3*2**52 while the other sits at zero, so
    # the groups share no common offset. Separate max-abs scaling rounded
    # the clustered group to a common neighbor of 1.0, shrinking its SD
    # by a quarter and inflating d by a third (1.27e17 vs 9.55e16).
    # Exact moments: mean = offset - 1/50, sample variance = 4/100, so
    # the pooled SD is sqrt(1/2) * 0.2.
    offset = 3.0 * 2.0**52
    a = np.asarray([offset - 2.0] + [offset] * 99)
    b = np.zeros(100)
    expected = (offset - 0.02) / (np.sqrt(0.5) * 0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cohens_d(a, b) == pytest.approx(expected, rel=1e-14, abs=0.0)
        assert cohens_d(a[::-1], b) == pytest.approx(expected, rel=1e-14, abs=0.0)
        assert cohens_d(b, a) == pytest.approx(-expected, rel=1e-14, abs=0.0)


def test_cohens_d_preserves_spacing_scale_mean_difference() -> None:
    # The mean difference is two thirds of one float64 spacing at the
    # offset; forming either mean at the pivot's magnitude would round
    # it away. Exact: difference -2/3, SD_a = 2/sqrt(3), pooled SD =
    # sqrt(1/2) * 2/sqrt(3), so d = -sqrt(2/3).
    offset = 3.0 * 2.0**52
    a = np.asarray([offset - 2.0, offset, offset])
    b = np.full(3, offset)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cohens_d(a, b) == pytest.approx(
            -np.sqrt(2.0 / 3.0), rel=1e-14, abs=0.0
        )


def test_paired_effect_size_preserves_clustered_difference_spread() -> None:
    # Paired differences [offset - 2, offset, offset] have exact mean
    # offset - 2/3 and SD 2/sqrt(3). Reducing the binary-scaled
    # differences around a rounded mean inflated their SD by 22%.
    offset = 3.0 * 2.0**52
    a = np.asarray([offset - 2.0, offset, offset])
    b = np.zeros(3)
    expected = (offset - 2.0 / 3.0) / (2.0 / np.sqrt(3.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ttest_comparison(a, b, paired=True)
    assert result.effect_size == pytest.approx(expected, rel=1e-14, abs=0.0)
