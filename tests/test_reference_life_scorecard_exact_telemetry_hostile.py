"""Hostile checks: telemetry durations bind to their producer spellings.

Every telemetry duration is a ``time.monotonic`` difference or a
``0.0``-initialised accumulation of such differences, and the warmed mean
is the payload's single float division ``total / count``.  The validator
nevertheless read the five duration leaves through a reader that accepts
ints and ``-0.0``, and bound the mean only within 1e-12.  A mean 5e-13
above the producer division, an int ``0`` for a ``0.0`` total, or a
``-0.0`` mean therefore validated and minted a second canonical-JSON
record digest for identical timed evidence.  The ``total_seconds``
guard keeps its 1e-12 slack: the total is a separately measured clock
span, not a recompute of the timed parts.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

import pytest

from alberta_framework.benchmarks import reference_life_scorecard as scorecard

pytestmark = pytest.mark.unit


def _telemetry(
    *, total: float = 1.0, count: int = 3, mean: Any = None
) -> dict[str, Any]:
    return {
        "policy": dict(scorecard.TELEMETRY_POLICY),
        "setup_seconds": 0.25,
        "cold_step_seconds": 0.01,
        "warmed_step_seconds_total": total,
        "warmed_step_count": count,
        "warmed_step_seconds_mean": (total / count if count else None)
        if mean is None
        else mean,
        "total_seconds": 10.0,
    }


def test_genuine_telemetry_validates() -> None:
    rng = random.Random(20261218)
    for _ in range(200):
        count = rng.randint(0, 20000)
        total = 0.0
        for _ in range(min(count, 30)):
            total += rng.random() * 0.01
        if count > 30:
            total += rng.random() * count * 0.005
        telemetry = _telemetry(total=total, count=count)
        telemetry["total_seconds"] = (
            telemetry["setup_seconds"]
            + telemetry["cold_step_seconds"]
            + total
            + rng.random()
        )
        # The validator sees the JSON roundtrip of a producer payload.
        telemetry = json.loads(json.dumps(telemetry))
        _, warmed_count = scorecard._validate_telemetry(telemetry, path="run")
        assert warmed_count == count


def test_warmed_mean_binds_to_the_producer_division_exactly() -> None:
    for forged_mean in (1.0 / 3 + 5e-13, math.nextafter(1.0 / 3, 1.0)):
        with pytest.raises(ValueError, match="warmed timing is inconsistent"):
            scorecard._validate_telemetry(
                _telemetry(mean=forged_mean), path="run"
            )
    with pytest.raises(ValueError, match="warmed timing is inconsistent"):
        scorecard._validate_telemetry(
            _telemetry(total=0.0, mean=5e-13), path="run"
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("setup_seconds", 1),
        ("cold_step_seconds", True),
        ("warmed_step_seconds_total", 0),
        ("warmed_step_seconds_mean", 0),
        ("total_seconds", 10),
        ("warmed_step_seconds_mean", -0.0),
        ("warmed_step_seconds_total", -0.0),
        ("setup_seconds", -0.0),
    ],
)
def test_duration_leaves_refuse_int_and_negative_zero_spellings(
    field: str, value: Any
) -> None:
    telemetry = _telemetry(total=0.0, mean=0.0)
    telemetry[field] = value
    with pytest.raises(ValueError, match="must be a finite nonnegative number"):
        scorecard._validate_telemetry(telemetry, path="run")


def test_zero_count_telemetry_stays_valid() -> None:
    telemetry = _telemetry(total=0.0, count=0, mean=None)
    telemetry["warmed_step_seconds_mean"] = None
    _, warmed_count = scorecard._validate_telemetry(telemetry, path="run")
    assert warmed_count == 0
