import pytest

from alberta_framework.benchmarks.plasticity_comparators import noise_curvature_step_size

HUGE = 10**400


def test_huge_positive_safe_bound_behaves_like_infinite_bound():
    huge = noise_curvature_step_size(
        0.1, effective_step_size=0.01, safe_bound=HUGE, early_training=True
    )
    infinite = noise_curvature_step_size(
        0.1, effective_step_size=0.01, safe_bound=float("inf"), early_training=True
    )
    assert huge == infinite


def test_huge_negative_safe_bound_raises_value_error():
    with pytest.raises(ValueError, match="safe_bound must be an exact nonnegative scalar"):
        noise_curvature_step_size(
            0.1, effective_step_size=0.01, safe_bound=-HUGE, early_training=True
        )


def test_nan_safe_bound_still_rejected():
    with pytest.raises(ValueError, match="safe_bound must be an exact nonnegative scalar"):
        noise_curvature_step_size(
            0.1, effective_step_size=0.01, safe_bound=float("nan"), early_training=True
        )
