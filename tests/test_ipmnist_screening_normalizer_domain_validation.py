"""Numeric-domain validation for screening EMA normalizer kernels."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_screening import (
    EMANormState,
    ema_normalize,
    shift_adaptive_normalize,
    warm_restart_normalize,
)


def _state() -> EMANormState:
    return EMANormState(
        mean=jnp.zeros(2), var=jnp.ones(2), count=jnp.array(10.0, dtype=jnp.float32)
    )


@pytest.mark.parametrize("decay", [-1.0, 2.0, float("nan"), float("inf"), True, "0.99"])
def test_ema_normalize_rejects_out_of_domain_decay(decay) -> None:
    with pytest.raises(ValueError, match="decay must lie in"):
        ema_normalize(_state(), jnp.ones(2), decay, 1e-8)


@pytest.mark.parametrize("epsilon", [0.0, -1.0, float("nan"), float("inf"), True])
def test_ema_normalize_rejects_out_of_domain_epsilon(epsilon) -> None:
    with pytest.raises(ValueError, match="epsilon must lie in"):
        ema_normalize(_state(), jnp.ones(2), 0.99, epsilon)


def test_ema_normalize_valid_domains_unchanged() -> None:
    normalized, _ = ema_normalize(_state(), jnp.ones(2), 1.0, 1e-8)
    assert np.all(np.isfinite(np.asarray(normalized)))


_SHIFT = dict(
    decay=0.99,
    fast_decay=0.9,
    epsilon=1e-8,
    shift_k=1.0,
    shift_delta=0.02,
    shift_refractory=0.0,
)
_WARM = dict(
    decay=0.99,
    fast_decay=0.9,
    epsilon=1e-8,
    warm_threshold=1.0,
    warm_pad=0.01,
    warm_refractory=0.0,
)


@pytest.mark.parametrize(
    "override",
    [
        {"decay": -0.1},
        {"fast_decay": 1.5},
        {"epsilon": 0.0},
        {"shift_k": -1.0},
        {"shift_delta": float("nan")},
        {"shift_refractory": -1.0},
    ],
)
def test_shift_adaptive_normalize_rejects_out_of_domain_scalars(override) -> None:
    with pytest.raises(ValueError, match="must"):
        shift_adaptive_normalize(_state(), jnp.zeros(2), jnp.ones(2), **{**_SHIFT, **override})


@pytest.mark.parametrize(
    "override",
    [
        {"decay": float("nan")},
        {"fast_decay": -0.1},
        {"epsilon": -1e-8},
        {"warm_threshold": -1.0},
        {"warm_threshold": float("nan")},
        {"warm_pad": -0.01},
        {"warm_refractory": float("nan")},
    ],
)
def test_warm_restart_normalize_rejects_out_of_domain_scalars(override) -> None:
    with pytest.raises(ValueError, match="must"):
        warm_restart_normalize(_state(), jnp.zeros(2), jnp.ones(2), **{**_WARM, **override})


def test_untriggerable_thresholds_still_allowed() -> None:
    # Documented reductions: infinite threshold == plain EMA normalize.
    shifted = shift_adaptive_normalize(
        _state(), jnp.zeros(2), jnp.ones(2), **{**_SHIFT, "shift_k": float("inf")}
    )
    warmed = warm_restart_normalize(
        _state(), jnp.zeros(2), jnp.ones(2), **{**_WARM, "warm_threshold": float("inf")}
    )
    plain, _ = ema_normalize(_state(), jnp.ones(2), 0.99, 1e-8)
    np.testing.assert_array_equal(np.asarray(shifted[0]), np.asarray(plain))
    np.testing.assert_array_equal(np.asarray(warmed[0]), np.asarray(plain))
