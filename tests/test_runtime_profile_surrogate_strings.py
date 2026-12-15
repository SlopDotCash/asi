"""Surrogate runtime-profile strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.runtime_profile import _string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_string() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _string("field\ud800", label="field")


def test_ordinary_string_accepted() -> None:
    assert _string("field", label="field") == "field"
