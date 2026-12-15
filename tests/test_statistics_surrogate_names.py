"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.utils.statistics import SignificanceResult

pytestmark = pytest.mark.unit


def test_rejects_surrogate_method_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        SignificanceResult("t", 1.0, 0.01, True, 0.05, 0.5, "a\ud800", "b")


def test_ordinary_still_accepted() -> None:
    result = SignificanceResult("t", 1.0, 0.01, True, 0.05, 0.5, "a", "b")
    assert result.method_a == "a"
