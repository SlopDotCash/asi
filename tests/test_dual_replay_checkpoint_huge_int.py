"""Huge-int checkpoint floats must fail closed as ValueError."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.core.dual_replay import DualReplayMemory

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_checkpoint_array_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must contain finite float32 values"):
        DualReplayMemory._checkpoint_array(
            [[huge]], name="entries.observations", shape=(1, 1), dtype=np.float32
        )


def test_checkpoint_array_ordinary_values_still_accepted() -> None:
    array = DualReplayMemory._checkpoint_array(
        [[1, 0.5]], name="entries.observations", shape=(1, 2), dtype=np.float32
    )
    assert np.asarray(array).tolist() == [[1.0, 0.5]]
