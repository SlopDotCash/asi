"""A blank Timer name must be refused, not published as a nameless log line."""

from __future__ import annotations

import pytest

from alberta_framework.utils.timing import Timer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_timer_rejects_blank_name(name: str) -> None:
    with pytest.raises(ValueError, match="non-blank"):
        Timer(name, verbose=False)


def test_timer_accepts_non_blank_name() -> None:
    timer = Timer(" training ", verbose=False)
    assert timer.name == " training "


def test_timer_revalidates_mutated_blank_name() -> None:
    timer = Timer("training", verbose=False)
    timer.name = "  "
    with pytest.raises(ValueError, match="non-blank"), timer:
        pass
