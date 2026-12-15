"""Overflow behaviour of the noise-curvature critical step size bound."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.plasticity_comparators import (
    noise_curvature_critical_step_size,
)


def test_critical_step_size_recovers_finite_bound_when_numerator_overflows() -> None:
    # (1 - 0) * batch * 1e308 overflows float64, but the bound itself is
    # exactly the batch size: batch * 1e308 / 1e308.
    bound = noise_curvature_critical_step_size(
        batch_size=2_147_483_647,
        squared_gradient_mean=1e308,
        per_sample_gradient_variance=1e308,
        normalized_curvature_variance=0.0,
        safety_margin=0.0,
    )
    assert bound == 2_147_483_647.0


def test_critical_step_size_recovers_bound_when_combined_variance_overflows() -> None:
    # The combined variance 1e308 * 1e308 overflows to inf, which used to
    # collapse the bound to 0.0; the exact bound is 0.99 / 1e308.
    bound = noise_curvature_critical_step_size(
        batch_size=1,
        squared_gradient_mean=1e308,
        per_sample_gradient_variance=0.0,
        normalized_curvature_variance=1e308,
    )
    assert bound == pytest.approx(9.9e-309, rel=1e-2)
    assert bound > 0.0


def test_critical_step_size_rejects_bound_when_combined_variance_underflows() -> None:
    # The combined variance 5e-324 * 5e-324 underflows to 0.0, which used
    # to return the no-noise inf; the exact bound 1 / 5e-324 overflows
    # the finite scalar domain and must fail closed like the sibling
    # step-size overflow.
    with pytest.raises(ValueError, match="critical step size overflowed"):
        noise_curvature_critical_step_size(
            batch_size=1,
            squared_gradient_mean=5e-324,
            per_sample_gradient_variance=0.0,
            normalized_curvature_variance=5e-324,
            safety_margin=0.0,
        )


def test_critical_step_size_ordinary_and_no_noise_bounds_unchanged() -> None:
    assert (
        noise_curvature_critical_step_size(
            batch_size=2,
            squared_gradient_mean=4.0,
            per_sample_gradient_variance=2.0,
            normalized_curvature_variance=0.5,
            safety_margin=0.0,
        )
        == 2.0
    )
    assert noise_curvature_critical_step_size(
        batch_size=1,
        squared_gradient_mean=1.0,
        per_sample_gradient_variance=0.0,
        normalized_curvature_variance=0.0,
    ) == float("inf")
