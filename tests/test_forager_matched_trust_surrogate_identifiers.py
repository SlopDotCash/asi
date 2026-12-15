"""forager_matched_trust surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_trust import ForagerMatchedTrustError, _string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ForagerMatchedTrustError, match="must be valid UTF-8"):
        _string("id\ud800", "field")


def test_rejects_surrogate_label() -> None:
    with pytest.raises(ForagerMatchedTrustError, match="must be valid UTF-8"):
        _string("id", "field\udfff")


def test_ordinary_string_accepted() -> None:
    assert _string("id", "field") == "id"
