from __future__ import annotations

import copy
import dataclasses
import hashlib
from typing import Any, cast

import numpy as np
import pytest

import alberta_framework.evaluation.gradual_ipmnist_nonpromoting as gradual_report
from alberta_framework.benchmarks.ipmnist_gradual import (
    GradualInputPairResult,
    run_gradual_input_pair,
)
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig
from alberta_framework.evaluation.gradual_ipmnist_nonpromoting import (
    GradualInputDevelopmentPlan,
    build_gradual_input_development_report,
    validate_gradual_input_development_report,
)


def _tiny() -> tuple[np.ndarray, np.ndarray, GradualInputDevelopmentPlan]:
    x = np.asarray([[-1.0, -0.5, 0.5, 1.0], [1.0, 0.5, -0.5, -1.0]], dtype=np.float32)
    y = np.asarray([0, 1], dtype=np.int32)
    return (
        x,
        y,
        GradualInputDevelopmentPlan(
            seeds=(19,),
            config=IPMNISTConfig(
                n_tasks=2, task_length=2, input_dim=4, hidden1=3, hidden2=2, n_classes=2
            ),
            transition_steps=1,
        ),
    )


def _zero_run() -> tuple[
    np.ndarray, np.ndarray, GradualInputDevelopmentPlan, GradualInputPairResult
]:
    x, y, plan = _tiny()
    run = run_gradual_input_pair(
        x,
        y,
        learner_name="adamw_control",
        seed=19,
        config=plan.config,
        transition_steps=1,
    )
    zero = dataclasses.replace(
        run,
        correct_counts=np.zeros((2, plan.config.n_tasks), dtype=np.int32),
        loss_sums=np.zeros((2, plan.config.n_tasks), dtype=np.float64),
    )
    return x, y, plan, zero


def _rehashed(report: dict[str, Any]) -> dict[str, Any]:
    forged = copy.deepcopy(report)
    unsigned = dict(forged)
    del unsigned["result_sha256"]
    forged["result_sha256"] = hashlib.sha256(
        gradual_report._canonical_bytes(unsigned)
    ).hexdigest()
    return forged


def test_zero_loss_receipt_and_report_validate_with_canonical_zero() -> None:
    x, y, plan, run = _zero_run()
    report = build_gradual_input_development_report(plan, (run,), x, y)
    validate_gradual_input_development_report(report, x, y)
    metrics = cast(dict[str, Any], report)["records"][0]["arms"][0]["metrics"]
    assert metrics == {
        "correct": 0,
        "online_accuracy": 0.0,
        "loss_sum": 0.0,
        "mean_loss": 0.0,
    }
    assert gradual_report._canonical_bytes(metrics["loss_sum"]) == b"0.0"


def test_receipt_refuses_negative_zero_loss_sums() -> None:
    _, _, plan, run = _zero_run()
    for loss_sums in (
        np.array([[0.0, -0.0], [0.0, 0.0]], dtype=np.float64),
        np.full((2, plan.config.n_tasks), -0.0, dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="loss_sums must be finite and nonnegative"):
            dataclasses.replace(run, loss_sums=loss_sums)


def test_report_refuses_rehashed_negative_zero_metric_spellings() -> None:
    x, y, plan, run = _zero_run()
    report = cast(
        dict[str, Any], build_gradual_input_development_report(plan, (run,), x, y)
    )

    def mutated(**metrics: float) -> dict[str, Any]:
        forged = copy.deepcopy(report)
        forged["records"][0]["arms"][0]["metrics"].update(metrics)
        return _rehashed(forged)

    with pytest.raises(ValueError, match="metric numerators are invalid"):
        validate_gradual_input_development_report(
            mutated(loss_sum=-0.0, mean_loss=-0.0), x, y
        )
    with pytest.raises(ValueError, match="not derived from exact numerators"):
        validate_gradual_input_development_report(mutated(mean_loss=-0.0), x, y)
    with pytest.raises(ValueError, match="not derived from exact numerators"):
        validate_gradual_input_development_report(
            mutated(online_accuracy=-0.0), x, y
        )
    with pytest.raises(ValueError, match="metric numerators are invalid"):
        validate_gradual_input_development_report(
            mutated(loss_sum=-0.0, mean_loss=-0.0, online_accuracy=-0.0), x, y
        )


def test_report_negative_zero_controls_stay_refused() -> None:
    x, y, plan, run = _zero_run()
    report = cast(
        dict[str, Any], build_gradual_input_development_report(plan, (run,), x, y)
    )

    def mutated(**metrics: float) -> dict[str, Any]:
        forged = copy.deepcopy(report)
        forged["records"][0]["arms"][0]["metrics"].update(metrics)
        return _rehashed(forged)

    with pytest.raises(ValueError, match="metric numerators are invalid"):
        validate_gradual_input_development_report(
            mutated(loss_sum=-1.0, mean_loss=-0.25), x, y
        )
    with pytest.raises(ValueError, match="not derived from exact numerators"):
        validate_gradual_input_development_report(
            mutated(loss_sum=12.8, mean_loss=0.5), x, y
        )
    with pytest.raises(ValueError, match="loss_sums must be finite and nonnegative"):
        dataclasses.replace(
            run,
            loss_sums=np.array([[0.0, np.nan], [0.0, 0.0]], dtype=np.float64),
        )
