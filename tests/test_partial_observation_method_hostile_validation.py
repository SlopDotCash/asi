"""Leftover mode-parameter gates for ``PartialObservationWrapper``."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.streams.partial_observation import (
    MaskMode,
    PartialObservationWrapper,
)
from alberta_framework.streams.synthetic import RandomWalkStream

pytestmark = pytest.mark.unit


def _inner() -> RandomWalkStream:
    return RandomWalkStream(feature_dim=3, drift_rate=0.0, noise_std=0.0)


def _mask() -> jnp.ndarray:
    return jnp.array([True, True, False])


@pytest.mark.parametrize("mask_prob", ["yes", None, 0.9, 0.0, True])
def test_fixed_mode_rejects_leftover_mask_prob(mask_prob: object) -> None:
    with pytest.raises(ValueError, match="mask_prob"):
        PartialObservationWrapper(
            _inner(),
            mode=MaskMode.FIXED,
            fixed_mask=_mask(),
            mask_prob=mask_prob,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("schedule", ["junk", 5, (_mask(),)])
def test_fixed_mode_rejects_leftover_schedule(schedule: object) -> None:
    with pytest.raises(ValueError, match="schedule"):
        PartialObservationWrapper(
            _inner(),
            mode=MaskMode.FIXED,
            fixed_mask=_mask(),
            schedule=schedule,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("fixed_mask", ["junk", 5, _mask()])
def test_random_mode_rejects_leftover_fixed_mask(fixed_mask: object) -> None:
    with pytest.raises(ValueError, match="fixed_mask"):
        PartialObservationWrapper(
            _inner(),
            mode=MaskMode.RANDOM,
            fixed_mask=fixed_mask,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("schedule", ["junk", 5, (_mask(),)])
def test_random_mode_rejects_leftover_schedule(schedule: object) -> None:
    with pytest.raises(ValueError, match="schedule"):
        PartialObservationWrapper(
            _inner(),
            mode=MaskMode.RANDOM,
            schedule=schedule,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("mask_prob", [None, "yes", 0.9])
def test_periodic_mode_rejects_leftover_mask_prob(mask_prob: object) -> None:
    with pytest.raises(ValueError, match="mask_prob"):
        PartialObservationWrapper(
            _inner(),
            mode=MaskMode.PERIODIC,
            schedule=(_mask(),),
            mask_prob=mask_prob,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("fixed_mask", [5, "junk", _mask()])
def test_periodic_mode_rejects_leftover_fixed_mask(fixed_mask: object) -> None:
    with pytest.raises(ValueError, match="fixed_mask"):
        PartialObservationWrapper(
            _inner(),
            mode=MaskMode.PERIODIC,
            schedule=(_mask(),),
            fixed_mask=fixed_mask,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("inner", [None, 5, "stream"])
def test_wrapper_rejects_inner_without_feature_dim(inner: object) -> None:
    with pytest.raises(ValueError, match="inner"):
        PartialObservationWrapper(
            inner,  # type: ignore[arg-type]
            mode=MaskMode.FIXED,
            fixed_mask=_mask(),
        )


def test_each_mode_still_accepts_its_own_parameters() -> None:
    fixed = PartialObservationWrapper(_inner(), mode=MaskMode.FIXED, fixed_mask=_mask())
    random = PartialObservationWrapper(_inner(), mode=MaskMode.RANDOM, mask_prob=0.25)
    periodic = PartialObservationWrapper(
        _inner(), mode=MaskMode.PERIODIC, schedule=(_mask(),)
    )
    assert fixed.feature_dim == random.feature_dim == periodic.feature_dim == 3
