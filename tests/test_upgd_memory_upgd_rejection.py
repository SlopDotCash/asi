"""A rejected UPGD transaction must reject the whole UPGD-memory step.

UPGD rejects a step whose candidate state is non-finite by returning the
prior state exactly. UPGDUpdateResult carried no verdict, so the memory
wrapper could not see the rejection: it committed the memory/blend update,
forced the UPGD step counter forward, and reported update_applied=True even
though UPGD learned nothing.
"""

import jax
import jax.numpy as jnp

from alberta_framework.core.upgd_memory import UPGDMemoryConfig, UPGDMemoryLearner

_OBS = jnp.array([0.5, -0.5], dtype=jnp.float32)
_TARGET = jnp.array([1.0, 0.0], dtype=jnp.float32)


def _states_equal(a: object, b: object) -> bool:
    return bool(
        jax.tree_util.tree_all(
            jax.tree_util.tree_map(lambda x, y: bool(jnp.all(x == y)), a, b)
        )
    )


def test_overflowing_upgd_step_rejects_wrapper_step() -> None:
    # A huge (but valid: positive finite) step size makes the UPGD candidate
    # weights overflow to inf on an ordinary finite observation/target, so
    # the UPGD transaction rejects. The wrapper must reject with it.
    learner = UPGDMemoryLearner(
        UPGDMemoryConfig(
            feature_dim=2,
            n_heads=2,
            hidden_sizes=(4,),
            slots_per_class=2,
            upgd_step_size=3e38,
        )
    )
    initial = learner.init()
    result = learner.update(initial, _OBS, _TARGET)
    assert not bool(result.update_applied)
    assert _states_equal(result.state, initial)


def test_normal_upgd_step_still_applies() -> None:
    learner = UPGDMemoryLearner(
        UPGDMemoryConfig(feature_dim=2, n_heads=2, hidden_sizes=(4,), slots_per_class=2)
    )
    result = learner.update(learner.init(), _OBS, _TARGET)
    assert bool(result.update_applied)
