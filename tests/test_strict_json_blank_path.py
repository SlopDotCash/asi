"""Strict JSON loader blank paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework._strict_json import _require_path


def test_a_blank_path_is_refused() -> None:
    for value in ("", " ", "\t", Path("")):
        with pytest.raises(ValueError, match="path"):
            _require_path(value)
    assert _require_path("evidence.json") == Path("evidence.json")
