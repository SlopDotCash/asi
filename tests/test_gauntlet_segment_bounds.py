"""Gauntlet segment helpers must reject truncated squared-error traces."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.streams.gauntlet import (
    GauntletConfig,
    early_window_mse,
    gauntlet_scorecard,
    segment_mse,
    segment_slice,
)


def test_segment_slice_rejects_segment_beyond_trace() -> None:
    errors = jnp.ones((2, 800), dtype=jnp.float32)
    with pytest.raises(ValueError, match="segment"):
        segment_slice(errors, segment=8, segment_length=100)


def test_segment_mse_rejects_partially_present_segment() -> None:
    # Segment 8 is only half present: its trailing half is empty, which
    # used to score NaN instead of reporting the truncated trace.
    errors = jnp.ones((2, 850), dtype=jnp.float32)
    with pytest.raises(ValueError, match="segment"):
        segment_mse(errors, segment=8, segment_length=100)


def test_early_window_mse_rejects_partially_present_segment() -> None:
    errors = jnp.ones((2, 850), dtype=jnp.float32)
    with pytest.raises(ValueError, match="segment"):
        early_window_mse(errors, segment=8, segment_length=100, window=10)


def test_gauntlet_scorecard_rejects_truncated_program() -> None:
    config = GauntletConfig(segment_length=100)
    errors = jnp.ones((2, 850), dtype=jnp.float32)
    with pytest.raises(ValueError, match="segment"):
        gauntlet_scorecard(errors, config)


def test_complete_segments_still_score() -> None:
    errors = jnp.ones((2, 900), dtype=jnp.float32)
    assert segment_slice(errors, segment=8, segment_length=100).shape == (2, 100)
    assert float(segment_mse(errors, segment=8, segment_length=100)[0]) == 1.0
    assert float(early_window_mse(errors, segment=8, segment_length=100, window=10)[0]) == 1.0
    card = gauntlet_scorecard(errors, GauntletConfig(segment_length=100))
    assert float(card["savings_c_final"][0]) == 1.0
