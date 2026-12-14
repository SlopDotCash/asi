"""Hostile budget/count identities for the scan-resource gates."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework._scan_resources import (
    ScanBudget,
    require_jax_leading_length,
    require_matching_jax_leading_length,
    require_parallel_count,
    require_scan_steps,
    require_step_units,
)

_BUDGET = ScanBudget("test", maximum_steps=10, maximum_parallel=4, maximum_step_units=20)


@pytest.mark.parametrize("budget", [None, {"maximum_steps": 10}, 5, "budget"])
def test_scan_steps_rejects_hostile_budget(budget: object) -> None:
    with pytest.raises(ValueError, match="budget must be an exact ScanBudget"):
        require_scan_steps("steps", 2, budget)  # type: ignore[arg-type]


@pytest.mark.parametrize("budget", [None, 5])
def test_parallel_count_rejects_hostile_budget(budget: object) -> None:
    with pytest.raises(ValueError, match="budget must be an exact ScanBudget"):
        require_parallel_count("workers", 2, budget)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("steps", "parallel"),
    [(-5, 100), (0, 100), (True, True), (2.5, 3), ("2", 3), (3, None)],
)
def test_step_units_rejects_hostile_counts(steps: object, parallel: object) -> None:
    with pytest.raises(ValueError, match="must be a positive exact integer"):
        require_step_units(steps, parallel, _BUDGET)  # type: ignore[arg-type]


def test_step_units_rejects_hostile_budget() -> None:
    with pytest.raises(ValueError, match="budget must be an exact ScanBudget"):
        require_step_units(2, 3, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("ranks", [5, "12", {2: 1}, (True,), (2.0,), [2]])
def test_jax_leading_length_rejects_hostile_ranks(ranks: object) -> None:
    with pytest.raises(ValueError, match="ranks must be"):
        require_jax_leading_length(
            "x", jnp.zeros((2, 3)), _BUDGET, ranks=ranks  # type: ignore[arg-type]
        )


def test_jax_leading_length_rejects_scalar_array() -> None:
    with pytest.raises(ValueError, match="leading axis"):
        require_jax_leading_length("x", jnp.zeros(()), _BUDGET)


@pytest.mark.parametrize("expected", [True, 2.0, "2", None, -1, 0])
def test_matching_length_rejects_hostile_expected(expected: object) -> None:
    with pytest.raises(ValueError, match="expected must be a positive exact integer"):
        require_matching_jax_leading_length(
            "x", jnp.zeros((2, 3)), expected=expected  # type: ignore[arg-type]
        )


def test_matching_length_rejects_scalar_array() -> None:
    with pytest.raises(ValueError, match="leading axis"):
        require_matching_jax_leading_length("x", jnp.zeros(()), expected=1)


def test_valid_scan_resource_inputs_still_work() -> None:
    assert require_scan_steps("steps", 3, _BUDGET) == 3
    assert require_parallel_count("workers", 2, _BUDGET) == 2
    require_step_units(4, 5, _BUDGET)
    assert require_jax_leading_length("x", jnp.zeros((2, 3)), _BUDGET, ranks=(2,)) == 2
    require_matching_jax_leading_length("x", jnp.zeros((2, 3)), expected=2)
