"""Hostile-input gates for ``STOMPSpecArrays.from_specs``/``to_list``.

``from_specs`` iterated any container (a dict silently contributed its
keys) and read attributes off any element, so a duck-typed namespace
with ``feature_index=-1``, ``threshold=nan``, ``pseudo_reward_scale=-2``
and ``max_option_steps=0`` bypassed every ``SubtaskSpec`` invariant.
``to_list`` indexed the four arrays by the first array's length, so a
shorter array silently repeated its last element (JAX index clamping)
and a longer one was truncated.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from alberta_framework.core.options import STOMPSpecArrays, SubtaskSpec

SPEC = SubtaskSpec(
    feature_index=0, threshold=1.0, pseudo_reward_scale=2.0, max_option_steps=5
)


@pytest.mark.parametrize(
    "specs",
    [
        {SPEC: 1},
        "ab",
        None,
        5,
        (SPEC,),
        [SimpleNamespace(
            feature_index=-1,
            threshold=float("nan"),
            pseudo_reward_scale=-2.0,
            max_option_steps=0,
        )],
        [None],
    ],
)
def test_from_specs_rejects_hostile_containers_and_elements(specs):
    with pytest.raises(ValueError, match="specs"):
        STOMPSpecArrays.from_specs(specs)


def _arrays(n_feature, n_threshold, n_scale, n_steps):
    return STOMPSpecArrays(
        feature_indices=jnp.zeros((n_feature,), dtype=jnp.int32),
        thresholds=jnp.ones((n_threshold,), dtype=jnp.float32),
        pseudo_reward_scales=jnp.ones((n_scale,), dtype=jnp.float32),
        max_option_steps=jnp.full((n_steps,), 5, dtype=jnp.int32),
    )


@pytest.mark.parametrize(
    "lengths",
    [(2, 1, 2, 2), (2, 2, 3, 2), (1, 1, 1, 2), (0, 1, 0, 0)],
)
def test_to_list_rejects_mismatched_array_lengths(lengths):
    with pytest.raises(ValueError, match="length"):
        _arrays(*lengths).to_list()


def test_to_list_rejects_non_array_fields():
    arrays = STOMPSpecArrays(
        feature_indices=[0],  # type: ignore[arg-type]
        thresholds=jnp.ones((1,), dtype=jnp.float32),
        pseudo_reward_scales=jnp.ones((1,), dtype=jnp.float32),
        max_option_steps=jnp.full((1,), 5, dtype=jnp.int32),
    )
    with pytest.raises(ValueError, match="feature_indices"):
        arrays.to_list()


def test_spec_arrays_round_trip_unchanged():
    arrays = STOMPSpecArrays.from_specs([SPEC])
    assert arrays.to_list() == [SPEC]
    assert STOMPSpecArrays.from_specs([]).to_list() == []
