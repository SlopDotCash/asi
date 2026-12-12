"""x64 regression tests for interaction-feature candidate generation.

Under ``jax_enable_x64`` the imprint generator derived its parent indices from
``jnp.argsort``, which promotes to ``int64``, while the random and mutate
generators produce ``int32``. ``jax.lax.switch`` rejects branch bodies whose
output dtypes differ ("switch branches must have equal output types but they
differ"), so every candidate refresh in
:meth:`FixedBudgetInteractionLearner.update` failed under x64. These tests pin
the shared ``int32`` index contract of all three generators.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.feature_discovery import (
    GENERATOR_IMPRINT,
    GENERATOR_MUTATE_PARENT,
    GENERATOR_RANDOM,
)
from alberta_framework.core.interaction_features import FixedBudgetInteractionLearner

pytestmark = pytest.mark.unit


def _learner(generator_mix: tuple[float, float, float]) -> FixedBudgetInteractionLearner:
    return FixedBudgetInteractionLearner(
        n_features=4,
        n_tasks=2,
        replacement_interval=1,
        min_feature_age=0,
        candidate_count=2,
        candidate_min_age=0,
        generator_mix=generator_mix,
    )


def _forced_categorical(generator: int) -> Any:
    def forced(
        _key: jax.Array,
        _logits: jax.Array,
        *_args: object,
        **_kwargs: object,
    ) -> jax.Array:
        return jnp.asarray(generator, dtype=jnp.int32)

    return forced


@pytest.mark.parametrize(
    "generator", [GENERATOR_RANDOM, GENERATOR_MUTATE_PARENT, GENERATOR_IMPRINT]
)
def test_generate_one_outputs_stay_int32_under_x64(
    generator: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    with jax.enable_x64():
        assert jnp.asarray(0).dtype == jnp.int64  # precondition: x64 promotion is active
        learner = _learner((0.0, 0.0, 1.0))
        monkeypatch.setattr(jr, "categorical", _forced_categorical(generator))
        observation = jr.normal(jr.key(0), (6,)).astype(jnp.float32)

        outputs = learner._generate_one(
            jr.key(1),
            observation,
            jnp.zeros((4,), dtype=jnp.int32),
            jnp.ones((4,), dtype=jnp.int32),
            jnp.ones((4,), dtype=jnp.float32),
        )

    names = ("new_left", "new_right", "parent_a", "parent_b", "new_generation")
    assert len(outputs) == len(names)
    for name, leaf in zip(names, outputs, strict=True):
        assert leaf.dtype == jnp.int32, f"{name} has dtype {leaf.dtype} for generator {generator}"


def test_update_candidate_refresh_runs_under_x64() -> None:
    with jax.enable_x64():
        learner = _learner((0.0, 0.0, 1.0))
        state = learner.init(feature_dim=6, key=jr.key(0))
        observation = jr.normal(jr.key(1), (6,)).astype(jnp.float32)
        targets = jr.normal(jr.key(2), (2,)).astype(jnp.float32)

        result = learner.update(state, observation, targets)

    assert result.state.candidate_parent_a.dtype == jnp.int32
    assert result.state.candidate_parent_b.dtype == jnp.int32
    assert int(result.state.candidate_generator[0]) == GENERATOR_IMPRINT
