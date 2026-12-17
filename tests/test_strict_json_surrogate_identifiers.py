"""strict_json surrogate text must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework._strict_json import load_strict_json_object_from_text

pytestmark = pytest.mark.unit


def test_rejects_surrogate_string_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        load_strict_json_object_from_text('{"a": "bad\ud800"}', label="metadata")


def test_rejects_surrogate_object_key() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        load_strict_json_object_from_text('{"bad\udfff": 1}', label="metadata")


def test_ordinary_text_accepted() -> None:
    assert load_strict_json_object_from_text('{"a": 1}', label="metadata") == {"a": 1}
