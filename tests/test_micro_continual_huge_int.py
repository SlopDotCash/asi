"""Huge-int fail-closed gates for public micro result records.

``_require_builtin_finite_real`` accepts exact ``int`` scalars for
``MicroRunResult.overall_accuracy`` and ``wall_clock_seconds``; an int beyond
the float64 range used to leak ``OverflowError`` from ``float(value)`` past
the gate's documented ``ValueError`` refusal.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks.micro_continual import (
    MicroRunResult,
    MicroStreamConfig,
    _require_builtin_finite_real,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400

_TINY = MicroStreamConfig(
    family="input_permutation",
    n_regimes=4,
    regime_length=25,
    dim=6,
    n_classes=3,
    n_components=2,
    component_sparsity=2,
    class_sparsity=0.5,
)


def _legal_micro_run_result(**overrides: object) -> MicroRunResult:
    payload: dict[str, object] = {
        "family": "input_permutation",
        "arm_name": "sgd_raw",
        "mechanism": "sgd",
        "hyperparameters": {"step_size": 0.01, "weight_decay": 0.0},
        "seed": 0,
        "hidden1": 8,
        "hidden2": 6,
        "stream_config": _TINY,
        "per_regime_accuracy": np.zeros((_TINY.n_regimes,)),
        "per_regime_loss": np.zeros((_TINY.n_regimes,)),
        "per_regime_plasticity": np.zeros((_TINY.n_regimes,)),
        "overall_accuracy": 0.5,
        "wall_clock_seconds": 1.0,
    }
    payload.update(overrides)
    return MicroRunResult(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_builtin_finite_real_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a finite built-in real number"):
        _require_builtin_finite_real(huge, context="probe")


def test_builtin_finite_real_keeps_ordinary_numbers() -> None:
    assert _require_builtin_finite_real(3, context="probe") == 3.0
    assert _require_builtin_finite_real(1.5, context="probe") == 1.5
    with pytest.raises(ValueError, match="must be a finite built-in real number"):
        _require_builtin_finite_real(float("inf"), context="probe")


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_micro_run_result_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match="overall_accuracy"):
        _legal_micro_run_result(overall_accuracy=huge)
    with pytest.raises(ValueError, match="wall_clock_seconds"):
        _legal_micro_run_result(wall_clock_seconds=huge)


def test_micro_run_result_keeps_ordinary_int_scalars() -> None:
    legal = _legal_micro_run_result(overall_accuracy=1, wall_clock_seconds=3)
    assert legal.overall_accuracy == 1.0
    assert legal.wall_clock_seconds == 3.0
