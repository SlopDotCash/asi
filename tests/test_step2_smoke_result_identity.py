"""Step 2 smoke results must gate config identity and MSE domain.

Steps 1/5/6/7/9/10/11/12 smoke results require an exact config type and an
exact config dictionary; the two Step 2 results validated neither, so
``config=object()`` was credited and ``to_dict()`` later leaked
``AttributeError`` from ``self.config.to_dict()``. ``final_window_mse`` was
also gated with the signed ``_require_real`` while Step 1 gates the same
quantity with ``_require_nonnegative_real``; a negative mean squared error
is impossible evidence.
"""

from __future__ import annotations

import pytest

from alberta_framework.steps.step2 import (
    Step2AssociativeConfig,
    Step2AssociativeSmokeResult,
    Step2KernelConfig,
    Step2SmokeResult,
)

pytestmark = pytest.mark.unit


def _legal(**overrides: object) -> Step2SmokeResult:
    payload: dict[str, object] = {
        "config": Step2KernelConfig(),
        "steps": 4,
        "seed": 0,
        "final_window_mse": 0.5,
        "metrics_shape": (4, 3),
        "finite": True,
        "learner_config": {},
    }
    payload.update(overrides)
    return Step2SmokeResult(**payload)  # type: ignore[arg-type]


def _legal_associative(**overrides: object) -> Step2AssociativeSmokeResult:
    payload: dict[str, object] = {
        "config": Step2AssociativeConfig(),
        "steps": 4,
        "seed": 0,
        "initial_window_nll": 1.0,
        "final_window_nll": 0.5,
        "metrics_shape": (4, 3),
        "finite": True,
        "learner_config": {},
    }
    payload.update(overrides)
    return Step2AssociativeSmokeResult(**payload)  # type: ignore[arg-type]


def test_smoke_result_refuses_non_config_identities() -> None:
    with pytest.raises(TypeError, match="exact Step2KernelConfig"):
        _legal(config=object())
    with pytest.raises(TypeError, match="exact Step2KernelConfig"):
        _legal(config=None)
    with pytest.raises(TypeError, match="exact dictionary"):
        _legal(learner_config=[])


def test_associative_smoke_result_refuses_non_config_identities() -> None:
    with pytest.raises(TypeError, match="exact Step2AssociativeConfig"):
        _legal_associative(config=object())
    with pytest.raises(TypeError, match="exact dictionary"):
        _legal_associative(learner_config="probe")


def test_smoke_result_refuses_negative_mse() -> None:
    with pytest.raises(ValueError, match="final_window_mse must be non-negative"):
        _legal(final_window_mse=-0.5)


def test_smoke_results_keep_legal_records() -> None:
    legal = _legal()
    assert legal.final_window_mse == 0.5
    assert legal.to_dict()["config"] == Step2KernelConfig().to_dict()
    assert _legal(final_window_mse=0.0).final_window_mse == 0.0
    associative = _legal_associative()
    assert associative.final_window_nll == 0.5
    assert associative.to_dict()["metrics_shape"] == [4, 3]
