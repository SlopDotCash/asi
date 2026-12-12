"""Timer names must be printable: lone surrogates fail at construction."""

from __future__ import annotations

import pytest

from alberta_framework.utils.timing import Timer


@pytest.mark.parametrize("name", ["\ud800op", "op\udcff", "\ud83d"])
def test_timer_rejects_surrogate_name_at_construction(name: str) -> None:
    with pytest.raises(ValueError, match="UTF-8 encodable"):
        Timer(name=name)


def test_timer_rejects_name_mutated_to_surrogate() -> None:
    timer = Timer(name="op", verbose=False)
    timer.name = "\ud800op"
    with pytest.raises(ValueError, match="UTF-8 encodable"):
        with timer:
            pass
    with pytest.raises(ValueError, match="UTF-8 encodable"):
        repr(timer)


def test_timer_accepts_non_ascii_name() -> None:
    timer = Timer(name="opé-✓", verbose=False)
    with timer:
        pass
    assert timer.duration >= 0
    assert "opé-✓" in repr(timer)
