"""Timer name validation (alberta_framework.utils.timing)."""

from __future__ import annotations

import pytest

from alberta_framework.utils.timing import Timer


def test_timer_refuses_an_empty_or_blank_name() -> None:
    for name in ("", " ", "\t"):
        with pytest.raises(ValueError, match="name"):
            Timer(name)
    assert Timer("Training").name == "Training"
