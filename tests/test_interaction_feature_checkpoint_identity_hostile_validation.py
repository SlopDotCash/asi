"""Hostile learner/state identities for interaction-feature checkpoint helpers."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core import interaction_features as mod


class _FakeDuck:
    def _require_state_contract(self, *args, **kwargs) -> None:
        return None

    def memory_accounting(self, *args) -> dict:
        return {}

    def to_config(self) -> dict:
        return {}


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, _FakeDuck()])
def test_save_rejects_hostile_learner_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact"):
        mod.save_interaction_feature_checkpoint(
            hostile, None, tmp_path / "ckpt", feature_dim=2
        )
    assert not (tmp_path / "ckpt").exists()


def test_save_rejects_learner_subclass_identity(tmp_path) -> None:
    class _Subclass(mod.FixedBudgetInteractionLearner):
        pass

    with pytest.raises(TypeError, match=r"learner must be an exact"):
        mod.save_interaction_feature_checkpoint(
            _Subclass.__new__(_Subclass), None, tmp_path / "ckpt", feature_dim=2
        )


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_save_rejects_hostile_state_identity(hostile, tmp_path) -> None:
    learner = mod.FixedBudgetInteractionLearner.__new__(mod.FixedBudgetInteractionLearner)
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.save_interaction_feature_checkpoint(
            learner, hostile, tmp_path / "ckpt", feature_dim=2
        )
    assert not (tmp_path / "ckpt").exists()


@pytest.mark.parametrize(
    "hostile", [None, 5, "abc", {}, [jnp.zeros(3)], (jnp.zeros(3),)]
)
def test_measure_rejects_non_state(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.measure_interaction_feature_state_nbytes(hostile)
