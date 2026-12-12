"""Negative-zero canonicalization for duration formatting."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.timing import format_duration

pytestmark = pytest.mark.unit


def test_format_duration_canonicalizes_negative_zero() -> None:
    assert format_duration(-0.0) == "0.00s"
    assert format_duration(np.float64(-0.0)) == "0.00s"
    assert format_duration(0.0) == "0.00s"
