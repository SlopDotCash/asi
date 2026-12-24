"""Huge-int campaign scalars must fail closed as ValueError."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alberta_framework.benchmarks.ipmnist_campaign_tools import (
    _finite_scalar,
    across_seed_spread,
    seed_means,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_finite_scalar_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a finite built-in number"):
        _finite_scalar(huge, name="score")


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_across_seed_spread_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="values must be finite"):
        across_seed_spread([huge, 0.5])  # type: ignore[list-item]


def test_seed_means_refuses_huge_int_accuracy(tmp_path: Path) -> None:
    payload = {
        "schema": "alberta.ipmnist_screening.shard.v1",
        "seed": 0,
        "config": {"n_tasks": 2},
        "noise_mode": "step",
        "per_task_accuracy": [10**400, 0.5],
    }
    (tmp_path / "arm_seed0.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid per_task_accuracy"):
        seed_means(tmp_path, "arm")


def test_ordinary_values_still_accepted() -> None:
    assert _finite_scalar(3, name="score") == 3.0
    assert _finite_scalar(0.5, name="score") == 0.5
    assert across_seed_spread([0.5, 0.5]) == 0.0
