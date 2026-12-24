"""Canonical-zero gates for bounded-elastic receipts and matched campaigns.

``_float`` returned ``-0.0`` unchanged: it compares equal to ``0.0`` (so it
passes the registered-hyperparameter equality gate) but serializes
differently in the runner's canonical JSON, so identical evidence bound two
different ``result_sha256`` digests by zero spelling alone.  The matched
runner also discarded the validator's normalized payload, so a re-signed
campaign whose stored rows spelled zero as ``-0.0`` (including
``timing_seconds``, which reexecution copies from the claim) validated
against a digest the genuine producer never emitted.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, cast

import numpy as np
import pytest

import alberta_framework.evaluation.bounded_elastic_matched_runner as runner
from alberta_framework.benchmarks.ipmnist_screening import ScreeningRunResult
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig
from alberta_framework.evaluation.bounded_elastic_ipmnist_nonpromoting import (
    _float,
    registered_bounded_elastic_hyperparameters,
    validate_bounded_elastic_development_result,
)

SMALL = IPMNISTConfig(n_tasks=1, task_length=5000, input_dim=2, hidden1=4, hidden2=2, n_classes=2)


def _data() -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(10_000, dtype=np.float32).reshape(5000, 2) / 10_000.0
    y = np.arange(5000, dtype=np.int32) % 2
    return x, y


def _resign(value: dict[str, Any]) -> None:
    unsigned = dict(value)
    unsigned.pop("result_sha256", None)
    value["result_sha256"] = hashlib.sha256(runner._canonical(unsigned)).hexdigest()


def _fake_run(
    data_x: np.ndarray,
    data_y: np.ndarray,
    spec: object,
    seed: int,
    config: IPMNISTConfig,
) -> ScreeningRunResult:
    del data_x, data_y
    resolved = cast(Any, spec)
    value = 0.5 + float(
        runner.TEST_ONLY_SEEDS.index(seed) + tuple(runner.ARMS).index(resolved.name)
    ) / 100.0
    return ScreeningRunResult(
        config_name=resolved.name,
        base_learner="upgd_w",
        hyperparameters=registered_bounded_elastic_hyperparameters(resolved.name),
        seed=seed,
        config=config,
        per_task_accuracy=np.asarray([value], dtype=np.float64),
        per_task_loss=np.asarray([1.0 - value], dtype=np.float64),
        per_task_plasticity=np.asarray([value], dtype=np.float64),
        wall_clock_seconds=1.0,
    )


def _campaign(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(runner, "run_screening_config", _fake_run)
    return cast(
        dict[str, Any],
        runner._run_bounded_elastic_matched_authorized(
            *_data(),
            config=SMALL,
            seeds=runner.TEST_ONLY_SEEDS,
            _capability=runner._TEST_EXECUTION_CAPABILITY,
        ),
    )


def _validate(value: dict[str, Any]) -> None:
    runner._validate_bounded_elastic_matched_authorized(
        value,
        *_data(),
        config=SMALL,
        seeds=runner.TEST_ONLY_SEEDS,
        _capability=runner._TEST_EXECUTION_CAPABILITY,
    )


def test_float_canonicalizes_negative_zero() -> None:
    assert math.copysign(1.0, _float(-0.0, context="x", nonnegative=True)) == 1.0
    assert math.copysign(1.0, _float(-0.0, context="x")) == 1.0
    assert _float(1.5, context="x") == 1.5
    assert _float(-2.25, context="x") == -2.25


def test_float_still_refuses_non_finite_and_negative() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite float"):
            _float(bad, context="x")
    with pytest.raises(ValueError, match="nonnegative"):
        _float(-1.0, context="x", nonnegative=True)


def test_validated_result_stores_canonical_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _campaign(monkeypatch)
    row_result = copy.deepcopy(result["rows"][0]["result"])
    row_result["metrics"]["mean_loss"] = -0.0
    validated = validate_bounded_elastic_development_result(row_result)
    metrics = cast(dict[str, float], validated["metrics"])
    assert math.copysign(1.0, metrics["mean_loss"]) == 1.0


def test_campaign_rejects_resigned_negative_zero_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _campaign(monkeypatch)
    forged = copy.deepcopy(result)
    forged["rows"][0]["result"]["resources"]["timing_seconds"] = -0.0
    _resign(forged)
    with pytest.raises(ValueError, match="canonical validated form"):
        _validate(forged)


def test_campaign_rejects_resigned_negative_zero_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _campaign(monkeypatch)
    forged = copy.deepcopy(result)
    forged["rows"][0]["result"]["metrics"]["mean_loss"] = -0.0
    forged["aggregate"] = runner._aggregate(forged["rows"])
    _resign(forged)
    with pytest.raises(ValueError, match="canonical validated form"):
        _validate(forged)


def test_genuine_campaign_still_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _campaign(monkeypatch)
    _validate(copy.deepcopy(result))
