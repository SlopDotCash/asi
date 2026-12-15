"""External qualification blank bounded strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.external_qualification import _bounded_exact_string


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="reference"):
            _bounded_exact_string(value, name="reference", maximum_bytes=256)
    assert _bounded_exact_string("paper", name="reference", maximum_bytes=256) == "paper"
