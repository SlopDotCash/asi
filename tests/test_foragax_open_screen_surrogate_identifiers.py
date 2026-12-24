"""foragax_open_screen surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.foragax_open_screen import ScreenError, _require_string

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ScreenError, match="must be valid UTF-8"):
        _require_string("id\ud800", "field")


def test_rejects_surrogate_label() -> None:
    with pytest.raises(ScreenError, match="must be valid UTF-8"):
        _require_string("id", "field\udfff")


def test_ordinary_string_accepted() -> None:
    assert _require_string("id", "field") == "id"
