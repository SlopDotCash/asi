"""Numeric-domain validation for the SNR reset mask."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_screening import snr_reset_mask

_SILENCE = jnp.asarray([100.0], dtype=jnp.float32)
_RATE = jnp.asarray([0.01], dtype=jnp.float32)
_AGE = jnp.asarray([100.0], dtype=jnp.float32)
_VALID = dict(eta=0.005, rate_decay=0.999, rate_floor=1e-4)


@pytest.mark.parametrize(
    "override",
    [
        {"eta": -0.1},
        {"eta": 2.0},
        {"eta": float("nan")},
        {"eta": float("inf")},
        {"eta": True},
        {"rate_decay": -0.1},
        {"rate_decay": 2.0},
        {"rate_decay": float("nan")},
        {"rate_floor": -1.0},
        {"rate_floor": 0.9},
        {"rate_floor": float("nan")},
    ],
)
def test_snr_reset_mask_rejects_out_of_domain_scalars(override) -> None:
    with pytest.raises(ValueError, match="must lie in"):
        snr_reset_mask(_SILENCE, _RATE, _AGE, **{**_VALID, **override})


def test_snr_reset_mask_valid_domains_unchanged() -> None:
    # eta = 0 disables resets exactly (documented reduction pin).
    disabled = snr_reset_mask(_SILENCE, _RATE, _AGE, **{**_VALID, "eta": 0.0})
    np.testing.assert_array_equal(np.asarray(disabled), np.asarray([False]))
    enabled = snr_reset_mask(_SILENCE, _RATE, _AGE, **_VALID)
    assert enabled.dtype == jnp.bool_
