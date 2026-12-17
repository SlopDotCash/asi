"""reference_life surrogate configuration must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.reference_life import _canonical_json

pytestmark = pytest.mark.unit


def test_rejects_surrogate_string_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _canonical_json({"implementation_id": "bad\ud800"})


def test_rejects_surrogate_object_key() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _canonical_json({"bad\udfff": 1})


def test_ordinary_configuration_accepted() -> None:
    assert _canonical_json({"a": 1}) == '{"a":1}'
