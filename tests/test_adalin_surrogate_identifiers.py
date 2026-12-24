"""adalin surrogate JSON must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.adalin import _require_builtin_json

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_builtin_json({"id": "x\ud800"})


def test_rejects_surrogate_key() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _require_builtin_json({"id\udfff": 1})


def test_ordinary_json_accepted() -> None:
    assert _require_builtin_json({"id": ["x", 1, None]}) is None
