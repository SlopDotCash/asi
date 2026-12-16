"""The pinned-image scorers must reject unusable horizons up front.

``score_rewards`` compared only the array shape against ``horizon``, so a
zero horizon fell through to the EMA tail bookkeeping and raised an
internal ``RuntimeError`` instead of a contract ``ValueError``, while
``True`` and ``1.0`` horizons silently scored a one-step trace and were
echoed back as the horizon.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks import _foragax_open_screen_scorer as scorer
from alberta_framework.benchmarks import _foragax_open_screen_scorer_v3 as scorer_v3

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("module", [scorer, scorer_v3])
@pytest.mark.parametrize("horizon", [0, -1, True, 1.0, "3"])
def test_score_rewards_rejects_unusable_horizon(module: object, horizon: object) -> None:
    rewards = np.zeros(1, dtype=np.float64)
    with pytest.raises(ValueError, match="horizon must be a positive"):
        module.score_rewards(rewards, horizon)  # type: ignore[attr-defined,arg-type]


@pytest.mark.parametrize("module", [scorer, scorer_v3])
def test_score_rewards_still_scores_a_valid_horizon(module: object) -> None:
    result = module.score_rewards(  # type: ignore[attr-defined]
        np.array([1.0, 2.0], dtype=np.float64), 2
    )
    assert result["reward_shape"] == [2]
    assert result["ema_sample_count"] == 1
