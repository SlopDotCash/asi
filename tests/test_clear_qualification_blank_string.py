"""CLEAR qualification blank bounded strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.clear_qualification import _exact_str


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="archive role"):
            _exact_str(value, "archive role", maximum=32)
    assert _exact_str("train", "archive role", maximum=32) == "train"
