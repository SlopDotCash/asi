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


class _HostileArray:
    calls = 0

    @property
    def shape(self) -> tuple[int, ...]:
        type(self).calls += 1
        raise AssertionError("hostile shape hook ran")


def test_budget_rejects_hostile_and_oversized_axis_identities_without_coercion() -> None:
    budget = ScanBudget("test", maximum_steps=4, maximum_parallel=2, maximum_step_units=6)
    for value in (True, 1.0, "1", 5):
        with pytest.raises(ValueError):
            require_scan_steps("steps", value, budget)
    for value in (True, 3):
        with pytest.raises(ValueError):
            require_parallel_count("workers", value, budget)
    assert require_scan_steps("steps", 3, budget) == 3
    assert require_parallel_count("workers", 2, budget) == 2
    require_step_units(3, 2, budget)
    with pytest.raises(ValueError, match="step-units"):
        require_step_units(4, 2, budget)


def test_array_gate_checks_identity_before_shape_metadata() -> None:
    budget = ScanBudget("test", maximum_steps=4)
    hostile = _HostileArray()
    _HostileArray.calls = 0
    with pytest.raises(TypeError, match="JAX array"):
        require_jax_leading_length("values", hostile, budget)
    assert _HostileArray.calls == 0


def test_array_gate_binds_rank_budget_and_matching_length() -> None:
    budget = ScanBudget("test", maximum_steps=4)
    primary = jnp.zeros((3, 2), dtype=jnp.float32)
    matching = jnp.ones((3,), dtype=jnp.float32)
    assert require_jax_leading_length("primary", primary, budget, ranks=(2,)) == 3
    require_matching_jax_leading_length("matching", matching, expected=3)
    with pytest.raises(ValueError, match="primary sequence length"):
        require_matching_jax_leading_length(
            "mismatch", jnp.zeros((2,), dtype=jnp.float32), expected=3
        )


def test_step_units_rejects_axes_that_are_not_positive_exact_integers() -> None:
    budget = ScanBudget("test", maximum_steps=4, maximum_parallel=2, maximum_step_units=6)
    for bad in (0, -3, True, 1.5, float("nan")):
        with pytest.raises(ValueError, match="positive exact integer"):
            require_step_units(bad, 2, budget)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="positive exact integer"):
            require_step_units(3, bad, budget)  # type: ignore[arg-type]


def test_array_gate_rejects_scalar_arrays_as_value_errors() -> None:
    budget = ScanBudget("test", maximum_steps=4)
    scalar = jnp.zeros((), dtype=jnp.float32)
    with pytest.raises(ValueError, match="leading axis"):
        require_jax_leading_length("scalar", scalar, budget)
    with pytest.raises(ValueError, match="leading axis"):
        require_jax_leading_length("scalar", scalar, budget, ranks=(1,))
    with pytest.raises(ValueError, match="leading axis"):
        require_matching_jax_leading_length("scalar", scalar, expected=1)


def test_array_gate_rejects_unusable_rank_and_expected_declarations() -> None:
    budget = ScanBudget("test", maximum_steps=4)
    values = jnp.zeros((3, 2), dtype=jnp.float32)
    for ranks in ((), (0,), (-1,), (True,), [2]):
        with pytest.raises(ValueError, match="ranks must be"):
            require_jax_leading_length("values", values, budget, ranks=ranks)  # type: ignore[arg-type]
    for expected in (0, -1, True, 3.0):
        with pytest.raises(ValueError, match="expected must be"):
            require_matching_jax_leading_length(
                "values", values, expected=expected  # type: ignore[arg-type]
            )
