import pytest

from alberta_framework.utils.timing import Timer


def test_timer_rejects_unbounded_name() -> None:
    with pytest.raises(ValueError, match="at most 1024 characters"):
        Timer("x" * 1025)


def test_timer_accepts_bounded_name() -> None:
    timer = Timer("x" * 1024, verbose=False)
    assert len(timer.name) == 1024


def test_timer_revalidates_mutated_name_length() -> None:
    timer = Timer("training", verbose=False)
    timer.name = "x" * 1025
    with pytest.raises(ValueError, match="at most 1024 characters"):
        with timer:
            pass
