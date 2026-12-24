"""Huge-int Label-EMNIST hyperparameters must fail closed as ValueError."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks.upgd_label_emnist import (
    ADAMW_PROTOCOL_HYPERPARAMETERS,
    LabelEMNISTConfig,
    LabelEMNISTRunResult,
)

pytestmark = pytest.mark.unit

TINY = LabelEMNISTConfig(
    n_tasks=3, task_length=8, input_dim=6, hidden1=8, hidden2=4, n_classes=5
)


def _result(hyperparameters: dict[str, object]) -> LabelEMNISTRunResult:
    return LabelEMNISTRunResult(  # type: ignore[arg-type]
        learner="adamw",
        hyperparameters=hyperparameters,
        seeds=(0,),
        config=TINY,
        per_task_accuracy=np.zeros((1, TINY.n_tasks)),
        per_task_loss=np.zeros((1, TINY.n_tasks)),
        per_task_plasticity=np.zeros((1, TINY.n_tasks)),
        average_online_accuracy=np.zeros((1,)),
        wall_clock_seconds=1.0,
    )


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_hyperparameters_refuse_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="hyperparameters values must be finite"):
        _result({"step_size": huge})


def test_ordinary_hyperparameters_still_accepted() -> None:
    result = _result(dict(ADAMW_PROTOCOL_HYPERPARAMETERS))
    assert result.hyperparameters["step_size"] == ADAMW_PROTOCOL_HYPERPARAMETERS["step_size"]
