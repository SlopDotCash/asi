"""Single-step CBP updates must preserve exact host clocks.

The scan loop (``run_cbp_learning_loop``) already restores the incoming
Python-float ``birth_timestamp``/``uptime_s`` of the underlying MLP state;
the single-step ``update`` entry points did not, narrowing both clocks to
float32 on every host call.
"""

import jax.numpy as jnp
import jax.random as jr

from alberta_framework.core.continual_backprop import (
    CBPMLPLearner,
    CBPMultiHeadMLPLearner,
    ContinualBackpropConfig,
)

BIRTH = 1700000000.125  # float32 rounds this to 1700000000.0
UPTIME = 2**24 + 0.25  # float32 rounds this to 16777216.0


def test_multi_head_single_step_preserves_host_clocks() -> None:
    learner = CBPMultiHeadMLPLearner(
        n_heads=1,
        hidden_sizes=(4,),
        cbp_config=ContinualBackpropConfig(enabled=False),
        step_size=0.05,
        sparsity=0.0,
    )
    state = learner.init(feature_dim=2, key=jr.key(0))
    state = state.replace(
        mlp_state=state.mlp_state.replace(
            birth_timestamp=BIRTH,
            uptime_s=UPTIME,
        )
    )

    result = learner.update(
        state,
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.float32),
    )
    clocks = result.state.mlp_state

    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == BIRTH
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == UPTIME


def test_single_output_single_step_preserves_host_clocks() -> None:
    learner = CBPMLPLearner(
        hidden_sizes=(4,),
        cbp_config=ContinualBackpropConfig(enabled=False),
        step_size=0.05,
        sparsity=0.0,
    )
    state = learner.init(feature_dim=2, key=jr.key(0))
    state = state.replace(
        multi_state=state.multi_state.replace(
            mlp_state=state.multi_state.mlp_state.replace(
                birth_timestamp=BIRTH,
                uptime_s=UPTIME,
            )
        )
    )

    result = learner.update(
        state,
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    clocks = result.state.multi_state.mlp_state

    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == BIRTH
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == UPTIME
