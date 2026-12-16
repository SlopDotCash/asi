"""Native supervised ArmResult accuracies must use canonical zero."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.native_supervised_suite import (
    ArmResult,
    ResourceReceipt,
)


def _receipt() -> ResourceReceipt:
    return ResourceReceipt(
        data_steps=1,
        data_bytes_read=0,
        model_queries=1,
        parameter_updates=0,
        replay_inserts=0,
        replay_samples=0,
        logical_compute_units=0,
        persistent_bytes=1,
        peak_replay_bytes=0,
        elapsed_ns=0,
    )


def test_negative_zero_online_accuracy_is_refused() -> None:
    with pytest.raises(ValueError, match="online_accuracy"):
        ArmResult(
            arm_id="online_sgd",
            online_accuracy=-0.0,
            task_accuracies=(0.0,),
            receipt=_receipt(),
        )


def test_negative_zero_task_accuracy_is_refused() -> None:
    with pytest.raises(ValueError, match="task accuracies"):
        ArmResult(
            arm_id="online_sgd",
            online_accuracy=0.0,
            task_accuracies=(-0.0,),
            receipt=_receipt(),
        )


def test_canonical_zero_accuracy_is_accepted() -> None:
    result = ArmResult(
        arm_id="online_sgd",
        online_accuracy=0.0,
        task_accuracies=(0.0,),
        receipt=_receipt(),
    )
    assert result.online_accuracy == 0.0
