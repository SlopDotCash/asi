"""Huge-integer JSON numbers must fail closed in the UPGD nonpromoting validator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alberta_framework.evaluation.upgd_ipmnist_nonpromoting import (
    EXPECTED_CONFIG,
    EXPECTED_HYPERPARAMETERS,
    UPGD_IPMNIST_PARTIAL_SCHEMA,
    validate_upgd_ipmnist_partials,
)

pytestmark = pytest.mark.unit

_HUGE_INT = 10**400


def _partial_payload(learner: str = "upgd_w", seed: int = 0) -> dict[str, object]:
    task_length = EXPECTED_CONFIG["task_length"]
    accuracy = [
        float(np.float32((3300 + ((seed + task) % 101)) / task_length))
        for task in range(EXPECTED_CONFIG["n_tasks"])
    ]
    return {
        "schema": UPGD_IPMNIST_PARTIAL_SCHEMA,
        "learner": learner,
        "hyperparameters": dict(EXPECTED_HYPERPARAMETERS[learner]),
        "seeds": [seed],
        "config": dict(EXPECTED_CONFIG),
        "per_task_accuracy": [accuracy],
        "per_task_loss": [[1.0 + 0.001 * task for task in range(200)]],
        "per_task_plasticity": [[0.4 + 0.0001 * task for task in range(200)]],
        "wall_clock_seconds": 1000.0 + seed,
    }


def _validate_single_shard(tmp_path: Path, payload: dict[str, object]):
    path = tmp_path / "upgd_w_seed0.json"
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return validate_upgd_ipmnist_partials([path], expected_seeds=(0,))


def test_huge_int_accuracy_entry_fails_closed(tmp_path: Path) -> None:
    payload = _partial_payload()
    accuracy = payload["per_task_accuracy"]
    assert isinstance(accuracy, list)
    accuracy[0][0] = _HUGE_INT  # type: ignore[index]
    validation = _validate_single_shard(tmp_path, payload)
    assert not validation.valid
    assert any("finite JSON numbers" in error for error in validation.errors)


def test_huge_int_hyperparameter_fails_closed(tmp_path: Path) -> None:
    payload = _partial_payload()
    hyperparameters = payload["hyperparameters"]
    assert isinstance(hyperparameters, dict)
    first_key = next(iter(hyperparameters))
    hyperparameters[first_key] = _HUGE_INT
    validation = _validate_single_shard(tmp_path, payload)
    assert not validation.valid
    assert any("hyperparameters." in error for error in validation.errors)


def test_huge_int_wall_clock_fails_closed(tmp_path: Path) -> None:
    payload = _partial_payload()
    payload["wall_clock_seconds"] = _HUGE_INT
    validation = _validate_single_shard(tmp_path, payload)
    assert not validation.valid
    assert any("wall_clock_seconds" in error for error in validation.errors)


def test_ordinary_shard_reports_no_finite_number_error(tmp_path: Path) -> None:
    validation = _validate_single_shard(tmp_path, _partial_payload())
    assert not any("finite JSON numbers" in error for error in validation.errors)
