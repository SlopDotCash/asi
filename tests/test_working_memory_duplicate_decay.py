"""Each working-memory trace bank must declare distinct timescales."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.core.working_memory import WorkingMemoryConfig


@pytest.mark.parametrize(
    "field",
    ["observation_decay_rates", "action_decay_rates", "reward_decay_rates"],
)
def test_duplicate_decay_rates_are_rejected(field: str) -> None:
    kwargs = {"observation_dim": 2, "action_dim": 1, "reward_dim": 1, field: (0.5, 0.5)}
    with pytest.raises(ValueError, match="duplicate decay rates"):
        WorkingMemoryConfig(**kwargs)  # type: ignore[arg-type]


def test_rates_that_narrow_to_the_same_float32_are_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate decay rates"):
        WorkingMemoryConfig(
            observation_dim=2,
            observation_decay_rates=(0.1, float(np.float32(0.1))),
        )


def test_distinct_decay_rates_and_cross_bank_reuse_stay_legal() -> None:
    config = WorkingMemoryConfig(
        observation_dim=2,
        action_dim=1,
        observation_decay_rates=(0.5, 0.9),
        action_decay_rates=(0.5,),
    )
    assert config.observation_decay_rates == (0.5, 0.9)
    assert config.action_decay_rates == (0.5,)
