"""evidence_manifest surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.evidence_manifest import _require_exact_text

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_exact_text("field", "id\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_exact_text("field\udfff", "id")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_text("field", "id") == "id"
