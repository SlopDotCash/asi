"""Regression: a positive replay capacity cannot be charged zero bytes."""

import pytest

from alberta_framework.benchmarks.ipmnist_ceilings import FrozenFeatureCeiling


def test_positive_replay_capacity_rejects_zero_example_bytes() -> None:
    config = FrozenFeatureCeiling(method="replay", feature_dim=64, replay_capacity=5)
    with pytest.raises(ValueError, match="example_bytes must be positive"):
        config.persistent_replay_bytes(example_bytes=0)


def test_zero_replay_capacity_still_charges_zero_bytes() -> None:
    config = FrozenFeatureCeiling(method="randumb", feature_dim=64, replay_capacity=0)
    assert config.persistent_replay_bytes(example_bytes=0) == 0
