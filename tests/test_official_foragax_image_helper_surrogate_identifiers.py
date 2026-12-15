"""Official Foragax image-helper surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks._official_foragax_image_helper import (
    ImageHelperError,
    _require_exact_str,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ImageHelperError, match="must be valid UTF-8"):
        _require_exact_str("agent", "agent\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ImageHelperError, match="name must be valid UTF-8"):
        _require_exact_str("agent\udfff", "agent")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str("agent", "agent") == "agent"
