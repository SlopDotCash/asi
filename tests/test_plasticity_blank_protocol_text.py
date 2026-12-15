"""Plasticity comparators blank protocol text."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.plasticity_comparators import ComparatorProtocol


def _protocol(name: str) -> ComparatorProtocol:
    return ComparatorProtocol(
        name=name,
        paper="paper",
        adaptation="adaptation",
        mechanism_off="off",
        persistent_bytes=1,
        environment_or_data_steps=1,
        model_queries=1,
        timing_telemetry_seconds=1.0,
    )


def test_a_blank_name_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="name"):
            _protocol(value)
    assert _protocol("comparator").name == "comparator"
