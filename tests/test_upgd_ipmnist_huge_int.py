"""Huge-int JSON numbers must fail closed as ValueError in the UPGD IPMNIST lane.

A JSON integer token with more digits than float64 can represent (e.g. a
401-digit literal) parses to a Python ``int`` because the strict decoder's
``parse_float`` only sees decimal/exponent forms. Converting such an int with
``float()`` (or ``math.isfinite()`` on it) raises ``OverflowError``. The shard
validators and ``IPMNISTRunResult`` in ``benchmarks/upgd_ipmnist.py`` are
documented to fail closed with ``ValueError`` for malformed metrics, matching
the already-guarded sibling helper in ``benchmarks/upgd_label_emnist.py``.
These tests pin that contract at every conversion site on the shard path:
the shared ``_require_finite_real`` helper, the run-result hyperparameter
normalization, the shard hyperparameter gate, the shard matrix conversion,
and the shard ``wall_clock_seconds`` gate.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import alberta_framework.benchmarks.upgd_ipmnist as upgd_ipmnist
from alberta_framework.benchmarks.upgd_ipmnist import (
    IPMNISTConfig,
    IPMNISTRunResult,
    merge_partial_results,
    partial_payload,
    resolve_hyperparameters,
)

HUGE = 10**400
TINY = IPMNISTConfig(n_tasks=2, task_length=50, input_dim=16, hidden1=32, hidden2=16)


def _result(**overrides: object) -> IPMNISTRunResult:
    kwargs: dict[str, object] = {
        "learner": "upgd_w",
        "hyperparameters": resolve_hyperparameters("upgd_w"),
        "seeds": (0,),
        "config": TINY,
        "per_task_accuracy": np.asarray([[0.5, 0.6]], dtype=np.float64),
        "per_task_loss": np.asarray([[0.4, 0.3]], dtype=np.float64),
        "per_task_plasticity": np.asarray([[0.9, 0.8]], dtype=np.float64),
        "average_online_accuracy": np.asarray([0.55], dtype=np.float64),
        "wall_clock_seconds": 2.5,
    }
    kwargs.update(overrides)
    return IPMNISTRunResult(**kwargs)  # type: ignore[arg-type]


def _shard_path(tmp_path: Path, mutate: object) -> Path:
    payload = partial_payload(_result())
    payload = {**payload, "hyperparameters": dict(payload["hyperparameters"])}
    mutate(payload)  # type: ignore[operator]
    path = tmp_path / "shard.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_require_finite_real_rejects_huge_int_as_value_error(value: int) -> None:
    with pytest.raises(ValueError, match="must be a finite real number"):
        upgd_ipmnist._require_finite_real("wall_clock_seconds", value)


def test_require_finite_real_accepts_ordinary_numbers() -> None:
    assert upgd_ipmnist._require_finite_real("wall_clock_seconds", 3) == 3.0
    assert type(upgd_ipmnist._require_finite_real("x", 3)) is float
    assert upgd_ipmnist._require_finite_real("x", 1.5) == 1.5
    with pytest.raises(ValueError, match="must be a finite real number"):
        upgd_ipmnist._require_finite_real("x", float("inf"))


def test_run_result_rejects_huge_int_hyperparameter() -> None:
    with pytest.raises(ValueError, match="finite built-in numbers"):
        _result(hyperparameters={"step_size": HUGE})


def test_run_result_rejects_huge_int_wall_clock() -> None:
    with pytest.raises(ValueError, match="wall_clock_seconds must be a finite real"):
        _result(wall_clock_seconds=HUGE)


def test_merge_rejects_huge_int_wall_clock_shard(tmp_path: Path) -> None:
    path = _shard_path(
        tmp_path, lambda payload: payload.update(wall_clock_seconds=HUGE)
    )
    with pytest.raises(ValueError, match="wall_clock_seconds must be finite"):
        merge_partial_results([path])


def test_merge_rejects_huge_int_hyperparameter_shard(tmp_path: Path) -> None:
    def mutate(payload: dict[str, object]) -> None:
        hyperparameters = dict(payload["hyperparameters"])  # type: ignore[arg-type]
        hyperparameters["step_size"] = HUGE
        payload["hyperparameters"] = hyperparameters

    path = _shard_path(tmp_path, mutate)
    with pytest.raises(ValueError, match="hyperparameters must be finite named"):
        merge_partial_results([path])


def test_merge_rejects_huge_int_matrix_entry_shard(tmp_path: Path) -> None:
    path = _shard_path(
        tmp_path,
        lambda payload: payload.update(per_task_accuracy=[[HUGE, 0.6]]),
    )
    with pytest.raises(ValueError, match="per_task_accuracy must be a numeric matrix"):
        merge_partial_results([path])


def test_merge_accepts_genuine_shard(tmp_path: Path) -> None:
    path = _shard_path(tmp_path, lambda payload: None)
    merged = merge_partial_results([path])
    result = merged["upgd_w"]
    assert result.seeds == (0,)
    assert result.wall_clock_seconds == 2.5
    np.testing.assert_allclose(result.per_task_accuracy, [[0.5, 0.6]])
