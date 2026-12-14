"""steps_to_criterion must reject criteria that cannot score a segment.

A NaN or negative threshold can never be met by an EMA of squared errors,
so it silently returned the segment-length cap -- indistinguishable from a
learner that legitimately never reached criterion.  An infinite or boolean
threshold was met at step 0.  Empty, scalar, and rank-3 segments crashed
with IndexError or returned an undocumented shape instead of ValueError.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.streams.gauntlet import savings_ratio_steps, steps_to_criterion

_SQ = jnp.asarray([1.0, 0.5, 0.1, 0.01], dtype=jnp.float32)


@pytest.mark.parametrize(
    "threshold",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        True,
        False,
        "0.2",
        None,
        # Plain ints beyond float64 range used to leak OverflowError
        # from float(threshold) instead of the documented ValueError.
        10**400,
        -(10**400),
    ],
)
def test_invalid_threshold_is_rejected_not_scored(threshold: object) -> None:
    with pytest.raises(ValueError, match="threshold"):
        steps_to_criterion(_SQ, threshold)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "sq_segment",
    [
        jnp.zeros((0,), dtype=jnp.float32),
        jnp.zeros((2, 0), dtype=jnp.float32),
        jnp.asarray(0.01, dtype=jnp.float32),
        jnp.ones((2, 3, 4), dtype=jnp.float32),
    ],
)
def test_invalid_segment_shape_is_rejected(sq_segment: jnp.ndarray) -> None:
    with pytest.raises(ValueError, match="sq_segment"):
        steps_to_criterion(sq_segment, 0.2)


def test_savings_ratio_steps_inherits_threshold_validation() -> None:
    sq = jnp.ones((2, 72), dtype=jnp.float32)
    with pytest.raises(ValueError, match="threshold"):
        savings_ratio_steps(sq, 2, 4, 8, threshold=float("nan"))


def test_valid_thresholds_and_shapes_still_score() -> None:
    # Zero is a real criterion: only an exactly-zero EMA meets it.
    assert int(steps_to_criterion(jnp.zeros(4, dtype=jnp.float32), 0.0)) == 0
    assert int(steps_to_criterion(_SQ, 0.0)) == 4
    # Integer thresholds are ordinary finite criteria.
    assert int(steps_to_criterion(_SQ, 2)) == 0
    # A huge int that still fits in float64 is a finite criterion met
    # at step 0; only beyond-float64 ints are rejected (above).
    assert int(steps_to_criterion(_SQ, 10**308)) == 0
    batched = steps_to_criterion(jnp.stack([_SQ, jnp.zeros(4, dtype=jnp.float32)]), 0.2)
    np.testing.assert_array_equal(np.asarray(batched), [4, 0])


@pytest.mark.parametrize(
    "threshold",
    [np.float32(2.0), np.float64(2.0), np.int64(2), jnp.asarray(2.0), jnp.asarray(2)],
)
def test_numpy_and_jax_scalar_thresholds_still_score(threshold: object) -> None:
    assert int(steps_to_criterion(_SQ, threshold)) == 0  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "threshold",
    [
        np.bool_(True),
        np.float32(float("nan")),
        np.float64(float("inf")),
        jnp.asarray(-1.0),
        jnp.asarray(True),
        jnp.asarray([2.0]),
        np.asarray([2.0]),
    ],
)
def test_non_real_or_non_scalar_array_thresholds_are_rejected(
    threshold: object,
) -> None:
    with pytest.raises(ValueError, match="threshold"):
        steps_to_criterion(_SQ, threshold)  # type: ignore[arg-type]
