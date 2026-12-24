"""Derived bounded-elastic resources must stay in the receipt int32 domain."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.bounded_elastic_ipmnist_nonpromoting import (
    bounded_elastic_resource_expectations,
)


@pytest.mark.unit
def test_resource_expectations_refuse_derived_counters_above_int32() -> None:
    # Each dimension is an admissible positive int32, but the parameter
    # count is 100000 * 100000 + 100000 + 100000 + 1 + 2 + 2, so
    # peak_parameter_bytes alone is 40,000,800,020 > 2**31 - 1.  Receipt
    # resources are validated as signed int32, so this expectation record
    # could never validate and must be refused at derivation time.
    with pytest.raises(ValueError, match="exceeds signed int32"):
        bounded_elastic_resource_expectations(
            arm="bounded_structure_off",
            n_tasks=1,
            input_dim=100_000,
            hidden1=100_000,
            hidden2=1,
            n_classes=2,
        )


@pytest.mark.unit
def test_resource_expectations_unchanged_for_registered_shape() -> None:
    expectations = bounded_elastic_resource_expectations(
        arm="bounded_structure_off",
        n_tasks=1,
        input_dim=784,
        hidden1=300,
        hidden2=150,
        n_classes=10,
    )
    assert expectations["peak_active_hidden1_units"] == 150
    assert expectations["structure_events"] == 0
    assert all(value <= 2**31 - 1 for value in expectations.values())
