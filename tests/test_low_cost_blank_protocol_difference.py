"""Low-cost controls catalog blank protocol differences."""

from __future__ import annotations

import dataclasses

import pytest

from alberta_framework.benchmarks.low_cost_controls_ipmnist import LowCostCatalogEntry


def test_a_blank_protocol_difference_is_refused() -> None:
    entry = LowCostCatalogEntry()
    blank = (" ",) + entry.protocol_differences[1:]
    with pytest.raises(ValueError, match="protocol differences"):
        dataclasses.replace(entry, protocol_differences=blank).validate()
    entry.validate()
