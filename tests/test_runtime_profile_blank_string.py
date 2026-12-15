"""Runtime profile blank strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.runtime_profile import _string


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="platform"):
            _string(value, label="platform")
    assert _string("linux", label="platform") == "linux"
