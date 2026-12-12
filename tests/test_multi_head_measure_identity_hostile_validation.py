"""Hostile state/flag identities for multi-head byte-measure helpers."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core import multi_head_learner as mod


@pytest.mark.parametrize(
    "hostile", [None, 5, "abc", {}, [jnp.zeros(3)], (jnp.zeros(3),)]
)
def test_measure_rejects_non_state(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.measure_multi_head_mlp_state_nbytes(hostile)


@pytest.mark.parametrize("hostile", ["yes", 1, 0, None, [], jnp.array(True)])
def test_counter_rejects_non_bool_has_normalizer(hostile) -> None:
    with pytest.raises(TypeError, match=r"has_normalizer must be an exact bool"):
        mod.multi_head_lifetime_counter_nbytes(has_normalizer=hostile)


def test_counter_exact_bool_unchanged() -> None:
    assert mod.multi_head_lifetime_counter_nbytes(has_normalizer=False) > 0
    assert mod.multi_head_lifetime_counter_nbytes(
        has_normalizer=True
    ) == 2 * mod.multi_head_lifetime_counter_nbytes(has_normalizer=False)
