"""bounded_elastic_matched_runner surrogate payload must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.bounded_elastic_matched_runner import _canonical

pytestmark = pytest.mark.unit


def test_rejects_surrogate_string_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _canonical({"implementation_id": "bad\ud800"})


def test_rejects_surrogate_object_key() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _canonical({"bad\udfff": 1})


def test_ordinary_configuration_accepted() -> None:
    assert _canonical({"a": 1}) == b'{"a":1}'
