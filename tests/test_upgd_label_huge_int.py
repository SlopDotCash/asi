"""Huge-int fail-closed gate for public label-EMNIST result records.

``LabelEMNISTRunResult.__post_init__`` accepts exact ``int`` hyperparameters;
an int beyond the float64 range used to leak ``OverflowError`` from
``math.isfinite(value)`` past the gate's documented ``ValueError`` refusal.
The shard loader already refuses int hyperparameters through its exact-float
gate, so this closes the remaining public record boundary.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks.upgd_label_emnist import (
    LabelEMNISTConfig,
    LabelEMNISTRunResult,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400

_CONFIG = LabelEMNISTConfig(n_tasks=2, task_length=4, input_dim=8, hidden1=4, hidden2=3, n_classes=5)


def _legal_run_result(**overrides: object) -> LabelEMNISTRunResult:
    shape = (1, _CONFIG.n_tasks)
    payload: dict[str, object] = {
        "learner": "probe",
        "hyperparameters": {"step_size": 0.01},
        "seeds": (0,),
        "config": _CONFIG,
        "per_task_accuracy": np.zeros(shape),
        "per_task_loss": np.zeros(shape),
        "per_task_plasticity": np.zeros(shape),
        "average_online_accuracy": np.zeros((1,)),
        "wall_clock_seconds": 1.0,
    }
    payload.update(overrides)
    return LabelEMNISTRunResult(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_run_result_refuses_huge_int_hyperparameters(huge: int) -> None:
    with pytest.raises(
        ValueError, match="hyperparameters values must be finite built-in numbers"
    ):
        _legal_run_result(hyperparameters={"step_size": huge})


def test_run_result_keeps_ordinary_int_hyperparameters() -> None:
    legal = _legal_run_result(hyperparameters={"step_size": 1})
    assert legal.hyperparameters == {"step_size": 1.0}
    with pytest.raises(
        ValueError, match="hyperparameters values must be finite built-in numbers"
    ):
        _legal_run_result(hyperparameters={"step_size": float("inf")})
