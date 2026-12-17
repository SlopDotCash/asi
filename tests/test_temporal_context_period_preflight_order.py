"""The period-count resource gate runs before per-period canonicalization."""

from __future__ import annotations

import pytest

from alberta_framework.core import temporal_context
from alberta_framework.core.temporal_context import TemporalContextConfig


def test_working_set_gate_rejects_before_period_canonicalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_working_set(*args: object, **kwargs: object) -> None:
        raise ValueError("temporal-context update working set byte count")

    def canonicalization_must_not_run(name: str, value: object) -> float:
        raise AssertionError("period canonicalization ran before the resource gate")

    monkeypatch.setattr(
        temporal_context,
        "_preflight_temporal_context_update_working_set",
        reject_working_set,
    )
    monkeypatch.setattr(
        temporal_context, "_require_positive_real", canonicalization_must_not_run
    )

    with pytest.raises(ValueError, match="working set"):
        TemporalContextConfig(input_dim=1, periods=(50.0, 100.0))


def test_ordinary_periods_still_canonicalize() -> None:
    config = TemporalContextConfig(input_dim=2, periods=(50, 100.0))
    assert config.periods == (50.0, 100.0)
    assert config.output_dim() > 0
