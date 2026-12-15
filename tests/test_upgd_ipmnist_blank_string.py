"""UPGD IPMNIST blank strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.upgd_ipmnist import _require_nonempty_string


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="arm"):
            _require_nonempty_string("arm", value)
    assert _require_nonempty_string("arm", "upgd") == "upgd"
