"""new_directions_v5_v6_audit surrogate JSON must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.new_directions_v5_v6_audit import _primitive_json

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _primitive_json({"id": "x\ud800"})


def test_rejects_surrogate_key() -> None:
    with pytest.raises(ValueError, match="keys must be valid UTF-8"):
        _primitive_json({"id\udfff": 1})


def test_ordinary_json_accepted() -> None:
    assert _primitive_json({"id": ["x", 1, None]}) is None
