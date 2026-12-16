"""TemporalContextConfig periods must be unique after canonicalization."""

from __future__ import annotations

import pytest

from alberta_framework.core.temporal_context import TemporalContextConfig


def test_duplicate_periods_are_rejected() -> None:
    with pytest.raises(ValueError, match="periods must contain unique periods"):
        TemporalContextConfig(input_dim=2, periods=(50.0, 50.0))


def test_int_and_float_spellings_of_one_period_are_duplicates() -> None:
    with pytest.raises(ValueError, match="periods must contain unique periods"):
        TemporalContextConfig(input_dim=2, periods=(50, 50.0))


def test_distinct_and_empty_periods_still_work() -> None:
    assert TemporalContextConfig(input_dim=2, periods=(50.0, 100.0)).periods == (
        50.0,
        100.0,
    )
    assert TemporalContextConfig(input_dim=2, periods=()).periods == ()
