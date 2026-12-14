"""Negative zero must not split noise-curvature receipt identity."""

from __future__ import annotations

import copy
import json
import math
from typing import cast

import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_screening import (
    ScreeningRunResult,
    noise_curvature_development_result_payload,
    screening_spec,
)
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig
from alberta_framework.evaluation.noise_curvature_ipmnist_nonpromoting import (
    registered_arms,
    validate_matched_noise_curvature_results,
    validate_noise_curvature_development_result,
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _result(arm: str) -> ScreeningRunResult:
    return ScreeningRunResult(
        config_name=arm,
        base_learner="adamw",
        hyperparameters=dict(screening_spec(arm).hyperparameters),
        seed=0,
        config=IPMNISTConfig(
            n_tasks=1, task_length=40, input_dim=4, hidden1=3, hidden2=2, n_classes=2
        ),
        per_task_accuracy=np.asarray([0.5], dtype=np.float64),
        per_task_loss=np.asarray([0.0], dtype=np.float64),
        per_task_plasticity=np.asarray([0.1], dtype=np.float64),
        wall_clock_seconds=0.0,
        noise_mode="step",
        noise_pool_steps=None,
    )


def _genuine() -> dict[str, object]:
    return noise_curvature_development_result_payload(
        _result("noise_curvature_fixed_adam_l2"), outcome="inconclusive"
    )


def test_negative_zero_mode_metric_and_timing_canonicalize() -> None:
    genuine = _genuine()
    forged = copy.deepcopy(genuine)
    cast(dict[str, float], forged["hyperparameters"])["controller_mode"] = -0.0
    cast(dict[str, float], forged["metrics"])["mean_loss"] = -0.0
    cast(dict[str, object], forged["resources"])["timing_seconds"] = -0.0

    validated = validate_noise_curvature_development_result(forged)
    hp = cast(dict[str, float], validated["hyperparameters"])
    metrics = cast(dict[str, float], validated["metrics"])
    resources = cast(dict[str, object], validated["resources"])
    assert math.copysign(1.0, hp["controller_mode"]) == 1.0
    assert math.copysign(1.0, metrics["mean_loss"]) == 1.0
    assert math.copysign(1.0, cast(float, resources["timing_seconds"])) == 1.0
    assert _canonical(validated) == _canonical(genuine)


def test_validated_receipt_returns_normalized_hyperparameters_and_resources() -> None:
    genuine = _genuine()
    validated = validate_noise_curvature_development_result(copy.deepcopy(genuine))
    assert validated["hyperparameters"] == genuine["hyperparameters"]
    assert validated["resources"] == genuine["resources"]
    assert _canonical(validated) == _canonical(genuine)


def test_matched_panel_stores_one_zero_spelling() -> None:
    payloads = [
        noise_curvature_development_result_payload(_result(arm), outcome="inconclusive")
        for arm in registered_arms()
    ]
    forged = copy.deepcopy(payloads)
    cast(dict[str, float], forged[0]["hyperparameters"])["controller_mode"] = -0.0
    cast(dict[str, object], forged[0]["resources"])["timing_seconds"] = -0.0
    cast(dict[str, float], forged[1]["metrics"])["mean_loss"] = -0.0
    validated = validate_matched_noise_curvature_results(forged)
    assert _canonical(validated) == _canonical(payloads)


def test_nonfinite_and_negative_values_still_refused() -> None:
    genuine = _genuine()
    for bad in (float("nan"), float("inf"), -1.0):
        forged = copy.deepcopy(genuine)
        cast(dict[str, float], forged["metrics"])["mean_loss"] = bad
        with pytest.raises(ValueError, match="mean_loss"):
            validate_noise_curvature_development_result(forged)
    drifted = copy.deepcopy(genuine)
    cast(dict[str, float], drifted["hyperparameters"])["step_size"] = 2e-3
    with pytest.raises(ValueError, match="registered scheduler arm"):
        validate_noise_curvature_development_result(drifted)
