"""The legacy rule-discovery verdicts belong to the historical seed screen."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks.rule_discovery_summary import (
    build_legacy_rule_discovery_summary,
    build_rule_discovery_summary,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seeds", [(3, 4, 5), (0, 1), (0, 1, 2, 3), (2, 1, 0)])
def test_non_historical_seeds_do_not_get_historical_verdicts(
    seeds: tuple[int, ...],
) -> None:
    # The guard fires before any shard is read, so the directories need
    # not exist: a summary for other seeds must not carry verdict strings
    # quoting the historical screen's means.
    with pytest.raises(ValueError, match="historical seeds"):
        build_legacy_rule_discovery_summary(
            Path("screen"), Path("confirm"), seeds=seeds
        )
    with pytest.raises(ValueError, match="historical seeds"):
        build_rule_discovery_summary(Path("screen"), Path("confirm"), seeds=seeds)
