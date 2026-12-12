"""Finite float64 extremes must not overflow the FTL bootstrap copies."""

from __future__ import annotations

import math

import numpy as np

from alberta_framework.evaluation.ftl_decision_artifact import (
    _bootstrap_mean as artifact_bootstrap,
)
from alberta_framework.evaluation.ftl_decision_fidelity import (
    DecisionFidelityConfig,
    _bootstrap_mean as fidelity_bootstrap,
)

HUGE = 1e308
CONFIG = DecisionFidelityConfig()


def _both(values: list[float]) -> list[dict[str, object]]:
    array = np.asarray(values, dtype=np.float64)
    fidelity = fidelity_bootstrap(array, config=CONFIG, seed_offset=0)
    artifact = artifact_bootstrap(
        array, config=CONFIG, seed_offset=0, paired=True
    )
    return [
        {
            "estimate": fidelity.estimate,
            "lower": fidelity.lower,
            "upper": fidelity.upper,
        },
        artifact,
    ]


def test_ftl_bootstrap_constant_huge() -> None:
    for result in _both([HUGE, HUGE]):
        assert result["estimate"] == HUGE
        assert result["lower"] == HUGE
        assert result["upper"] == HUGE


def test_ftl_bootstrap_opposite_extremes_finite() -> None:
    for result in _both([-1.7e308, 1.7e308]):
        assert result["estimate"] == 0.0
        assert math.isfinite(float(result["lower"]))  # type: ignore[arg-type]
        assert math.isfinite(float(result["upper"]))  # type: ignore[arg-type]


def test_ftl_bootstrap_mixed_magnitude_not_flushed() -> None:
    for result in _both([-HUGE, 1e-16, 2e-16, HUGE]):
        assert result["estimate"] == 7.5e-17
        assert float(result["lower"]) <= 7.5e-17  # type: ignore[arg-type]
        assert float(result["upper"]) >= 7.5e-17  # type: ignore[arg-type]
