"""reference_life_checkpoint surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.reference_life_checkpoint import _require_str

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_str("life\ud800", path="manifest.lifecycle_id")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_str("life", path="manifest.lifecycle_id\udfff")


def test_ordinary_string_accepted() -> None:
    assert _require_str("life", path="manifest.lifecycle_id") == "life"
