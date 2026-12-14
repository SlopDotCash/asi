"""Hostile-input gates for ``init_cbp_state`` in core.continual_backprop.

The initializer read ``hidden_sizes`` through ``len``/``int()`` coercion
(a dict contributed its keys as layer widths, a list was accepted for
the tuple-typed argument), stored any object as ``rng_key``
(``None``/``5``/``"x"`` constructed fine and only crashed later inside
replacement sampling), and dereferenced ``mlp_state.trunk_params`` off
any duck-typed object, leaking a bare ``AttributeError`` for ``None``.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.continual_backprop import init_cbp_state
from alberta_framework.core.multi_head_learner import MultiHeadMLPLearner


@pytest.fixture(scope="module")
def mlp_state():
    learner = MultiHeadMLPLearner(n_heads=2, hidden_sizes=(4, 2), sparsity=0.0)
    return learner.init(feature_dim=3, key=jr.key(0))


@pytest.mark.parametrize(
    "hidden_sizes",
    [{4: "a", 2: "b"}, [4, 2], "42", (4.0, 2.0), (True, 2), None, 4],
)
def test_init_cbp_state_rejects_hostile_hidden_sizes(mlp_state, hidden_sizes):
    with pytest.raises(ValueError, match="hidden_sizes"):
        init_cbp_state(mlp_state, hidden_sizes, key=jr.key(1))


@pytest.mark.parametrize("key", [None, 5, "x", jnp.zeros((2,), dtype=jnp.int32)])
def test_init_cbp_state_rejects_hostile_key(mlp_state, key):
    with pytest.raises(ValueError, match="key"):
        init_cbp_state(mlp_state, (4, 2), key=key)


@pytest.mark.parametrize(
    "state",
    [
        None,
        SimpleNamespace(
            trunk_params=SimpleNamespace(
                weights=(jnp.zeros((4, 3)), jnp.zeros((2, 4)))
            )
        ),
    ],
)
def test_init_cbp_state_rejects_non_state(mlp_state, state):
    with pytest.raises(ValueError, match="mlp_state"):
        init_cbp_state(state, (4, 2), key=jr.key(1))


def test_init_cbp_state_valid_inputs_unchanged(mlp_state):
    state = init_cbp_state(mlp_state, (4, 2), key=jr.key(1))
    assert [u.shape for u in state.utilities] == [(4,), (2,)]
    linear = MultiHeadMLPLearner(n_heads=2, hidden_sizes=(), sparsity=0.0)
    linear_state = linear.init(feature_dim=3, key=jr.key(0))
    assert init_cbp_state(linear_state, (), key=jr.key(1)).utilities == ()
