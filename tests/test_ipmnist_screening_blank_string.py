"""IPMNIST screening blank strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.ipmnist_screening import _required_nonempty_string


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="arm"):
            _required_nonempty_string(value, context="arm")
    assert _required_nonempty_string("screening", context="arm") == "screening"
