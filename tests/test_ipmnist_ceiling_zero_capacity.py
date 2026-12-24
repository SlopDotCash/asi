"""Regression: a replay/in-context ceiling cannot declare zero capacity."""

import pytest

from alberta_framework.benchmarks.ipmnist_ceilings import FrozenFeatureCeiling


@pytest.mark.parametrize("method", ["replay", "in_context"])
def test_storage_ceiling_rejects_zero_replay_capacity(method: str) -> None:
    with pytest.raises(ValueError, match="positive replay_capacity"):
        FrozenFeatureCeiling(method=method, feature_dim=64, replay_capacity=0)  # type: ignore[arg-type]


def test_zero_capacity_stays_valid_for_frozen_feature_controls() -> None:
    config = FrozenFeatureCeiling(method="randumb", feature_dim=64, replay_capacity=0)
    assert config.mechanism_off is True
    assert (
        FrozenFeatureCeiling(
            method="replay", feature_dim=64, replay_capacity=1
        ).replay_capacity
        == 1
    )
