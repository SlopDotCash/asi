"""Forager matched Alberta worker surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks._forager_matched_alberta_worker import (
    MatchedAlbertaWorkerError,
    _require_exact_str,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(MatchedAlbertaWorkerError, match="must be valid UTF-8"):
        _require_exact_str("agent", "agent\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(MatchedAlbertaWorkerError, match="name must be valid UTF-8"):
        _require_exact_str("agent\udfff", "agent")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str("agent", "agent") == "agent"
