"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.evidence_manifest import _require_exact_text

pytestmark = pytest.mark.unit


def test_rejects_surrogate_text_as_value_error() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_exact_text("name", "a\ud800")


def test_ordinary_still_accepted() -> None:
    assert _require_exact_text("name", "spec-a") == "spec-a"
