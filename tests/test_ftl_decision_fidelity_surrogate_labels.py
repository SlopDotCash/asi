"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.ftl_decision_fidelity import DecisionMetrics

pytestmark = pytest.mark.unit


def _metrics(condition: str) -> DecisionMetrics:
    return DecisionMetrics(condition, 0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1)


def test_rejects_surrogate_condition() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _metrics("c\ud800")


def test_ordinary_still_accepted() -> None:
    assert _metrics("sparse_after_a1").condition == "sparse_after_a1"
