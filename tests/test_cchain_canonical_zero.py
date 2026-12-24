"""Canonical-zero gates for C-CHAIN development receipts.

``_float`` returned ``-0.0`` unchanged: it compares equal to ``0.0``, so it
passes the registered-hyperparameter equality gate and the
``diagnostic_updates``/``ntk_examples`` count-equality gates, but it
serializes differently in JSON.  A receipt spelling a zero metric or
hyperparameter as ``-0.0`` therefore validated and retained bytes that the
genuine producer (which emits ``0.0``) never produces, splitting receipt
identity by zero spelling alone.
"""

from __future__ import annotations

import copy
import math
from typing import Any, cast

import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_screening import (
    cchain_development_result_payload,
    run_screening_config,
    screening_spec,
)
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig
from alberta_framework.evaluation.cchain_ipmnist_nonpromoting import (
    _float,
    validate_cchain_development_result,
)


def _receipt() -> dict[str, Any]:
    config = IPMNISTConfig(
        n_tasks=1,
        task_length=4,
        input_dim=4,
        hidden1=3,
        hidden2=2,
        n_classes=2,
    )
    features = np.asarray(
        [
            [-1.0, -0.5, 0.5, 1.0],
            [1.0, 0.5, -0.5, -1.0],
            [-0.5, 1.0, -1.0, 0.5],
            [0.5, -1.0, 1.0, -0.5],
        ],
        dtype=np.float32,
    )
    labels = np.asarray([0, 1, 0, 1], dtype=np.int32)
    result = run_screening_config(
        features,
        labels,
        screening_spec("cchain_full"),
        0,
        config,
    )
    return cast(
        dict[str, Any],
        cchain_development_result_payload(result, outcome="inconclusive"),
    )


def test_float_canonicalizes_negative_zero() -> None:
    assert math.copysign(1.0, _float(-0.0, context="x")) == 1.0
    assert _float(1.5, context="x") == 1.5
    assert _float(0.0, context="x") == 0.0


def test_float_still_refuses_non_finite_and_out_of_range() -> None:
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="exact finite float"):
            _float(bad, context="x")


def test_validated_receipt_stores_canonical_zero_metric() -> None:
    receipt = _receipt()
    receipt["metrics"]["mean_online_accuracy"] = -0.0
    validated = validate_cchain_development_result(receipt)
    metrics = cast(dict[str, float], validated["metrics"])
    assert math.copysign(1.0, metrics["mean_online_accuracy"]) == 1.0


def test_validated_receipt_stores_canonical_zero_hyperparameter() -> None:
    receipt = _receipt()
    hyperparameters = cast(dict[str, float], receipt["hyperparameters"])
    zero_keys = [key for key, value in hyperparameters.items() if value == 0.0]
    assert zero_keys, "registered arm must expose a zero-valued hyperparameter"
    hyperparameters[zero_keys[0]] = -0.0
    validated = validate_cchain_development_result(receipt)
    validated_hp = cast(dict[str, float], validated["hyperparameters"])
    assert math.copysign(1.0, validated_hp[zero_keys[0]]) == 1.0


def test_genuine_receipt_still_validates() -> None:
    receipt = _receipt()
    validated = validate_cchain_development_result(copy.deepcopy(receipt))
    assert validated["metrics"] == receipt["metrics"]
