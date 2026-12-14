"""Finite float64 extremes must not overflow scorecard mean/sample-sd."""

from __future__ import annotations

import math

import pytest

from alberta_framework.benchmarks.new_directions_v5_v6_audit import (
    _mean as audit_mean,
)
from alberta_framework.benchmarks.reference_life_scorecard import (
    _mean as scorecard_mean,
)
from alberta_framework.benchmarks.reference_life_scorecard import (
    _sample_sd,
    _stderr,
)

HUGE = 1e308


@pytest.mark.parametrize("mean", [audit_mean, scorecard_mean])
def test_mean_constant_huge(mean) -> None:
    # math.fsum([HUGE, HUGE]) raises OverflowError on intermediate
    # overflow even though the mean itself is representable.
    assert mean([HUGE, HUGE]) == HUGE
    assert mean([-1.7e308, 1.7e308]) == 0.0


@pytest.mark.parametrize("mean", [audit_mean, scorecard_mean])
def test_mean_mixed_magnitude_not_flushed(mean) -> None:
    assert mean([-HUGE, 1e-16, 2e-16, HUGE]) == 7.5e-17
    assert mean([1.0, 2.0, 4.0]) == pytest.approx(7.0 / 3.0)


def test_sample_sd_huge_values_finite() -> None:
    # Squared deviations of 1e200 overflow float64; the sd does not.
    assert _sample_sd([1e200, -1e200]) == pytest.approx(math.sqrt(2.0) * 1e200)
    assert _sample_sd([HUGE, HUGE]) == 0.0
    assert _stderr([1e200, -1e200]) == pytest.approx(1e200)


def test_sample_sd_ordinary_values_unchanged() -> None:
    assert _sample_sd([1.0, 2.0, 3.0]) == 1.0
    assert _sample_sd([5.0]) == 0.0


@pytest.mark.parametrize("mean", [audit_mean, scorecard_mean])
def test_mean_multi_element_near_binary_boundary(mean) -> None:
    boundary = 2.0**512
    assert mean([boundary, boundary, boundary, boundary]) == boundary
    assert mean([boundary, -boundary, boundary]) == pytest.approx(boundary / 3.0)


def test_sample_sd_at_and_below_binary_boundary() -> None:
    # peak == 2**512: squared deviations are 2**1024, unrepresentable,
    # while the true sd sqrt(2) * 2**512 is finite.
    boundary = 2.0**512
    assert _sample_sd([boundary, -boundary]) == pytest.approx(
        math.sqrt(2.0) * boundary
    )
    # Each square (1e308) fits, but their fsum overflows unscaled.
    assert _sample_sd([1e154, -1e154]) == pytest.approx(math.sqrt(2.0) * 1e154)
    assert _sample_sd([1e-200, -1e-200]) == pytest.approx(math.sqrt(2.0) * 1e-200)
