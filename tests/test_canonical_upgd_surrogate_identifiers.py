"""canonical-upgd surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.core.canonical_upgd import _require_exact_str_strict

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_exact_str_strict("path", "path\ud800")


def test_rejects_surrogate_name() -> None:
    with pytest.raises(ValueError, match="name must be valid UTF-8"):
        _require_exact_str_strict("path\udfff", "path")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str_strict("path", "path") == "path"
