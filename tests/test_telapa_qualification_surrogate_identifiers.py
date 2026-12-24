"""telapa_qualification surrogate strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.telapa_qualification import _preflight_json_tree

pytestmark = pytest.mark.unit


def test_rejects_surrogate_json_string() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _preflight_json_tree({"key": "bad\ud800"})


def test_rejects_surrogate_json_key_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _preflight_json_tree({"bad\udfff": 1})


def test_ordinary_json_tree_accepted() -> None:
    _preflight_json_tree({"key": "ok"})
