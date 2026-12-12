"""Ensemble disagreement must survive a large common member offset."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core.learning_signals import (
    LearningSignalEstimator,
    LearningSignalEstimatorConfig,
)


def _observe(means: tuple[float, float], target: float):
    estimator = LearningSignalEstimator(
        LearningSignalEstimatorConfig(ensemble_size=2, target_dim=1)
    )
    _, signals = estimator.observe(
        estimator.init(),
        jnp.asarray(means, dtype=jnp.float32).reshape(2, 1),
        jnp.zeros((2, 1), dtype=jnp.float32),
        jnp.asarray([target], dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    return signals


@pytest.mark.parametrize(
    ("means", "expected_disagreement"),
    [
        # Population variance of {10_000_000, 10_000_001} is 0.25. The
        # float32 ensemble mean rounds to a member, so centering on it
        # reported 0.5 -- exactly double the true disagreement.
        ((10_000_000.0, 10_000_001.0), 0.25),
        # Population variance of {2**24, 2**24 + 2} is 1.0, not 2.0.
        ((16_777_216.0, 16_777_218.0), 1.0),
        # Population variance of {1_000_000, 1_000_000.0625} is
        # 0.03125**2 = 0.0009765625, not double that.
        ((1_000_000.0, 1_000_000.0625), 0.0009765625),
    ],
)
def test_epistemic_disagreement_keeps_sub_ulp_member_spread(
    means: tuple[float, float], expected_disagreement: float
) -> None:
    signals = _observe(means, target=means[0])
    assert float(signals.epistemic_disagreement) == pytest.approx(
        expected_disagreement, rel=1e-6
    )


def test_normalized_residual_uses_unrounded_ensemble_center() -> None:
    # True center is 1_000_000.03125, so the squared residual against a
    # 1_000_000 target equals the epistemic variance 0.0009765625 and the
    # normalized residual is ~1 (up to the 1e-6 variance floor). Centering
    # on the rounded float32 mean reported 2.0.
    signals = _observe((1_000_000.0, 1_000_000.0625), target=1_000_000.0)
    assert float(signals.normalized_residual) == pytest.approx(1.0, rel=1e-3)
