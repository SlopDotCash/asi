"""COOM qualification blank bounded strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.coom_qualification import _bounded_string


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="arm"):
            _bounded_string(value, name="arm")
    assert _bounded_string("coom", name="arm") == "coom"
