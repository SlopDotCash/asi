"""Host-method hostile inputs in streams must fail closed, not silently coerce."""

from __future__ import annotations

import pytest

from alberta_framework.streams.closed_loop import RiverSwimConfig, RiverSwimMDP
from alberta_framework.streams.gauntlet import ContextGatedFeatures, GauntletStream

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "policy",
    [None, 5, "01", b"\x00\x01", {0: 1, 1: 0}, {0, 1}],
)
def test_policy_average_reward_rejects_non_sequence_policy(policy: object) -> None:
    """A dict policy used to be read as its keys, ignoring the caller's values."""
    env = RiverSwimMDP(RiverSwimConfig(n_states=2))
    with pytest.raises(ValueError, match="policy must be a list or tuple"):
        env.policy_average_reward(policy)  # type: ignore[arg-type]


def test_policy_average_reward_still_accepts_list_and_tuple() -> None:
    env = RiverSwimMDP(RiverSwimConfig(n_states=2))
    assert env.policy_average_reward([0, 1]) == env.policy_average_reward((0, 1))


@pytest.mark.parametrize("exclusive", [None, 0, 1, "yes", "", []])
def test_context_gated_features_rejects_non_bool_exclusive(exclusive: object) -> None:
    """Truthiness used to pick the gating variant for non-bool identities."""
    with pytest.raises(TypeError, match="exclusive must be a boolean"):
        ContextGatedFeatures(GauntletStream(), exclusive=exclusive)  # type: ignore[arg-type]


def test_context_gated_features_still_accepts_bools() -> None:
    inner = GauntletStream()
    assert ContextGatedFeatures(inner, exclusive=True).feature_dim == inner.feature_dim + 2 * (
        inner.config.input_dim
    )
    assert ContextGatedFeatures(inner, exclusive=False).feature_dim > 0
