from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from alberta_framework.evaluation.continual_multiagent_artifact import (
    wilson_score_interval as multiagent_wilson,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    wilson_score_interval as recurring_wilson,
)


class _HostileInt(int):
    def __lt__(self, other: object) -> bool:
        raise AssertionError("hostile int comparison must not run")

    __le__ = __lt__
    __gt__ = __lt__
    __ge__ = __lt__


class _HostileFloat(float):
    def __lt__(self, other: object) -> bool:
        raise AssertionError("hostile float comparison must not run")

    __le__ = __lt__
    __gt__ = __lt__
    __ge__ = __lt__


@pytest.mark.parametrize("wilson", [recurring_wilson, multiagent_wilson])
@pytest.mark.parametrize(
    ("successes", "sample_size"),
    [
        (True, 1),
        (1, True),
        (1.0, 2),
        (1.5, 2),
        (1, 2.0),
        ("1", 2),
        (1, "2"),
        (None, 2),
        (1, None),
        (_HostileInt(1), 2),
        (1, _HostileInt(2)),
    ],
)
def test_wilson_rejects_non_exact_integer_counts(
    wilson: Any, successes: object, sample_size: object
) -> None:
    with pytest.raises(TypeError, match="exact integers"):
        wilson(successes, sample_size)


@pytest.mark.parametrize(
    "confidence_level",
    ["0.95", Decimal("0.95"), None, _HostileFloat(0.95)],
)
def test_multiagent_wilson_rejects_non_exact_float_confidence(
    confidence_level: object,
) -> None:
    with pytest.raises(TypeError, match="exact float"):
        multiagent_wilson(1, 2, confidence_level=confidence_level)


def test_wilson_exact_identities_still_accepted() -> None:
    for wilson in (recurring_wilson, multiagent_wilson):
        interval = wilson(1, 2)
        assert interval["estimate"] == 0.5
        assert interval["successes"] == 1
        assert type(interval["successes"]) is int
        assert interval["sample_size"] == 2
    assert multiagent_wilson(1, 2, confidence_level=0.8)["confidence_level"] == 0.8
