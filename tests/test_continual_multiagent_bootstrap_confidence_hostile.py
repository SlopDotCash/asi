"""Hostile confidence_level identities for the multi-agent paired bootstrap.

The continual-IA twin of this helper and ``ContinualMultiAgentConfig`` both
validate ``confidence_level`` through ``validated_float32_scalar``; the
multi-agent helper used a bare ``0.0 < confidence_level < 1.0`` comparison, so
a ``Decimal`` crashed late with ``TypeError`` after resampling, a string
crashed on comparison, and levels that narrow to the float32 endpoints
(``0.99999999`` -> 1.0, ``1e-50`` -> 0.0) were silently published.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent import (
    paired_bootstrap_mean_interval,
)

_DIFFERENCES = np.asarray([1.0, 2.0], dtype=np.float64)


@pytest.mark.parametrize(
    "confidence_level",
    [
        Decimal("0.95"),
        "0.95",
        True,
        None,
        float("nan"),
        float("inf"),
        0.0,
        1.0,
        -0.5,
        1.5,
        # Exact host values inside (0, 1) that narrow to a float32 endpoint.
        0.99999999,
        1e-50,
    ],
)
def test_paired_bootstrap_rejects_hostile_confidence_level(
    confidence_level: object,
) -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        paired_bootstrap_mean_interval(
            _DIFFERENCES,
            confidence_level=confidence_level,  # type: ignore[arg-type]
            resamples=100,
            seed=7,
        )


def test_paired_bootstrap_accepts_exact_float_confidence_level() -> None:
    interval = paired_bootstrap_mean_interval(
        _DIFFERENCES,
        confidence_level=0.95,
        resamples=100,
        seed=7,
    )
    assert interval.estimate == 1.5
    assert interval.confidence_level == 0.95
    assert type(interval.confidence_level) is float


@pytest.mark.parametrize(
    "confidence_level",
    [Fraction(19, 20), np.float32(0.95), np.float64(0.95)],
)
def test_paired_bootstrap_canonicalizes_real_confidence_level(
    confidence_level: object,
) -> None:
    interval = paired_bootstrap_mean_interval(
        _DIFFERENCES,
        confidence_level=confidence_level,  # type: ignore[arg-type]
        resamples=100,
        seed=7,
    )
    assert interval.estimate == 1.5
    assert type(interval.confidence_level) is float
    assert interval.confidence_level == float(np.float32(0.95))
