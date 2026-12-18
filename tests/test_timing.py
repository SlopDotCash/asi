"""Timer must not report a failed block as completed."""

from __future__ import annotations

import pytest

from alberta_framework.utils.timing import Timer, format_duration

pytestmark = pytest.mark.unit


def test_timer_reports_completed_only_on_success() -> None:
    messages: list[str] = []
    with Timer("Training", print_fn=messages.append):
        pass

    assert len(messages) == 1
    assert messages[0].startswith("Training completed in ")
    assert "failed after" not in messages[0]


def test_timer_reports_failed_after_on_exception() -> None:
    messages: list[str] = []
    with pytest.raises(RuntimeError, match="boom"):
        with Timer("Training", print_fn=messages.append):
            raise RuntimeError("boom")

    assert len(messages) == 1
    assert messages[0].startswith("Training failed after ")
    assert "completed in" not in messages[0]


def test_timer_still_records_duration_when_the_block_raises() -> None:
    with pytest.raises(ValueError):
        with Timer("Experiment", verbose=False) as timer:
            raise ValueError("no result")

    assert timer.duration > 0.0
    assert timer.end_time >= timer.start_time


def test_format_duration_rejects_negative_and_non_finite_durations() -> None:
    for bad in (-1.0, -90.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite, non-negative"):
            format_duration(bad)


def test_format_duration_still_formats_ordinary_durations() -> None:
    assert format_duration(0.5) == "0.50s"
    assert format_duration(90.5) == "1m 30.50s"
    assert format_duration(3665) == "1h 1m 5.00s"
