"""Huge-int fail-closed gate for public Forager result records.

``_require_result_scalar`` accepts exact ``int`` scalars for
``ForagerRunResult`` metrics and curves; an int beyond the float64 range
used to leak ``OverflowError`` from ``float(value)`` past the gate's
documented ``ValueError`` refusal. The sibling ``_require_real`` in the
same module already normalizes conversion failures to ``ValueError``.
"""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager import ForagerRunResult, _require_result_scalar

pytestmark = pytest.mark.unit

_HUGE = 10**400


def _legal_run_result(**overrides: object) -> ForagerRunResult:
    payload: dict[str, object] = {
        "agent": "probe",
        "privileged": False,
        "seed": 0,
        "steps": 1,
        "total_reward": 1.0,
        "mean_reward": 1.0,
        "final_window_mean_reward": 1.0,
        "final_ewm_reward": 1.0,
        "mean_ewm_reward": 1.0,
        "fov_last_10pct_ema_auc": 1.0,
        "mean_biome_regret": 0.0,
        "final_biome_regret": 0.0,
        "curve_steps": (1,),
        "curve_ewm_reward": (1.0,),
        "curve_window_reward": (1.0,),
        "duration_s": 1.0,
        "frames_per_second": 1.0,
        "environment": {},
        "metric_contract": {},
        "agent_metadata": {},
    }
    payload.update(overrides)
    return ForagerRunResult(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_result_scalar_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="probe must be finite"):
        _require_result_scalar(huge, name="probe")


def test_result_scalar_keeps_ordinary_numbers() -> None:
    assert _require_result_scalar(3, name="probe") == 3.0
    assert _require_result_scalar(1.5, name="probe") == 1.5
    with pytest.raises(ValueError, match="probe must be finite"):
        _require_result_scalar(float("inf"), name="probe")


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_run_result_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match="total_reward must be finite"):
        _legal_run_result(total_reward=huge)
    with pytest.raises(ValueError, match="curve_ewm_reward must be finite"):
        _legal_run_result(curve_ewm_reward=(huge,))


def test_run_result_keeps_ordinary_int_scalars() -> None:
    legal = _legal_run_result(total_reward=3, curve_ewm_reward=(2,))
    assert legal.total_reward == 3.0
    assert legal.curve_ewm_reward == (2.0,)
