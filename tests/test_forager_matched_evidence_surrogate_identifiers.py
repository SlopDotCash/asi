"""forager_matched_evidence surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_evidence import _string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _string("evidence\ud800", "bundle.name")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _string("evidence", "bundle.name\udfff")


def test_ordinary_string_accepted() -> None:
    assert _string("evidence", "bundle.name") == "evidence"
