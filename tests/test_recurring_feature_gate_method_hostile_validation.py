"""Hostile seed containers for the recurring-feature gate runner."""

from __future__ import annotations

from dataclasses import replace

import pytest

from alberta_framework.recurring_feature_gate import (
    RecurringFeatureProtocol,
    run_recurring_feature_gate,
)


@pytest.mark.parametrize(
    "seeds",
    [
        {0: 99, 1: 98},
        b"\x00\x01",
        "01",
        {0, 1},
        None,
        5,
        (seed for seed in (0, 1)),
    ],
)
def test_gate_seeds_require_exact_list_tuple_or_range(seeds: object) -> None:
    with pytest.raises(ValueError, match="seeds must be an exact list, tuple, or range"):
        run_recurring_feature_gate(seeds)  # type: ignore[arg-type]

@pytest.mark.parametrize("seeds", [(0, 1), [0, 1], range(2)])
def test_gate_valid_seed_containers_pass_the_gate(seeds: object) -> None:
    # An invalid protocol fails validation after the seed-container gate,
    # proving these containers were accepted without running the gate.
    protocol = replace(RecurringFeatureProtocol(), steps_per_phase=0)
    with pytest.raises(ValueError, match="steps_per_phase"):
        run_recurring_feature_gate(seeds, protocol=protocol)  # type: ignore[arg-type]
