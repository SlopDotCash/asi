"""PhaseWindowRecord window counts cannot exceed the phase step count."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.scale_robust_feature import PhaseWindowRecord

pytestmark = pytest.mark.unit


def _phase(**overrides: object) -> PhaseWindowRecord:
    fields: dict[str, object] = {
        "phase_index": 0,
        "phase_name": "scale",
        "step_count": 10,
        "nonfinite_steps": 1,
        "phase_squared_error_sum": 1.0,
        "early_squared_error_sum": 1.0,
        "early_count": 2,
        "tail_squared_error_sum": 1.0,
        "tail_count": 3,
        "asymptotic_squared_error_sum": 1.0,
        "asymptotic_count": 5,
    }
    fields.update(overrides)
    return PhaseWindowRecord(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field", ["nonfinite_steps", "early_count", "tail_count", "asymptotic_count"]
)
def test_phase_window_count_above_step_count_is_refused(field: str) -> None:
    with pytest.raises(ValueError, match="must not exceed step_count"):
        _phase(**{field: 11})


def test_phase_window_counts_at_step_count_are_legal() -> None:
    record = _phase(
        nonfinite_steps=10, early_count=10, tail_count=10, asymptotic_count=10
    )
    assert record.step_count == 10
