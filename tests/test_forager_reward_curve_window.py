"""Curve-window reward means must not cancel small rewards beside large ones."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks.forager_results import _reward_metrics

pytestmark = pytest.mark.unit


def test_curve_window_keeps_rewards_after_large_prefix() -> None:
    """[1e16, 1, 1] with a 2-step window: curve value is 1.0, not 0.0.

    Differencing a float64 prefix sum absorbed both 1.0 rewards into
    1e16, so the curve reported 0.0 for the same window whose
    final_window_mean (a direct mean) is 1.0.
    """
    result = _reward_metrics(
        np.asarray([1e16, 1.0, 1.0], dtype=np.float64),
        ewm_decay=0.0,
        record_every=3,
        final_window=2,
    )
    assert result[5] == (1, 3)
    assert result[7][-1] == 1.0
    assert result[7][-1] == result[1]


def test_curve_window_keeps_rewards_across_chunks() -> None:
    result = _reward_metrics(
        np.asarray([1e16, 1.0, 1.0], dtype=np.float64),
        ewm_decay=0.0,
        record_every=3,
        final_window=2,
        chunk_size=1,
    )
    assert result[7][-1] == 1.0


def test_curve_window_ordinary_rewards_unchanged() -> None:
    result = _reward_metrics(
        np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        ewm_decay=0.0,
        record_every=2,
        final_window=2,
    )
    assert result[5] == (1, 2, 4)
    assert result[7] == (1.0, 1.5, 3.5)
