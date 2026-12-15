"""Surrogate provenance strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.official_foragax import (
    OfficialForagaxValidationError,
    _require_string,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_string() -> None:
    with pytest.raises(OfficialForagaxValidationError, match="must be valid UTF-8"):
        _require_string("agent\ud800", label="agent")


def test_rejects_surrogate_labelled_value() -> None:
    with pytest.raises(OfficialForagaxValidationError, match="must be valid UTF-8"):
        _require_string("repo\udfff", label="source_repository")


def test_ordinary_string_accepted() -> None:
    assert _require_string("agent", label="agent") == "agent"
