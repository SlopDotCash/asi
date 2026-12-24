"""reference_life_scorecard surrogate JSON must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.reference_life_scorecard import _validate_json_value

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _validate_json_value({"id": "x\ud800"})


def test_rejects_surrogate_key() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _validate_json_value({"id\udfff": 1})


def test_rejects_surrogate_path() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _validate_json_value({"id": "x"}, path="$\ud800")


def test_ordinary_json_accepted() -> None:
    assert _validate_json_value({"id": ["x", 1, None]}) is None
