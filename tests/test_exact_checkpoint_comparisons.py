"""Checkpoint loaders must compare metadata/config exactly, not with ==.

Plain dict/list equality aliases bool with int and int with float, so a
metadata record edited from 1 to true (or a config leaf respelled from
1.0 to 1) passes ``restored_metadata != metadata`` change guards and
``to_config() != config`` canonical checks. The loaders below compare
through _exact_json_equal instead.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from alberta_framework.core import (
    experiential_memory_policy,
    interaction_features,
    model_replay_rehearsal,
    prototype_agent,
    world_model_ensemble,
)
from alberta_framework.core.experiential_memory import (
    ExperientialMemory,
    ExperientialMemoryConfig,
)
from alberta_framework.core.experiential_memory_policy import ExperientialMemoryPolicy
from alberta_framework.streams import recurring_multiagent

pytestmark = pytest.mark.unit

HELPERS = [
    interaction_features._exact_json_equal,
    world_model_ensemble._exact_json_equal,
    prototype_agent._exact_json_equal,
    recurring_multiagent._exact_json_equal,
    model_replay_rehearsal._exact_json_equal,
    experiential_memory_policy._exact_json_equal,
]

ALIAS_PAIRS = [
    ({"feature_dim": 1, "ok": True}, {"feature_dim": True, "ok": 1}),
    ({"utility_decay": 1.0}, {"utility_decay": 1}),
    ({"zero_sized_array_leaf_indices": [1, 2]}, {"zero_sized_array_leaf_indices": [True, 2]}),
    ({"a": {"b": [1.0]}}, {"a": {"b": [1]}}),
]


@pytest.mark.parametrize("exact_equal", HELPERS)
@pytest.mark.parametrize("left,right", ALIAS_PAIRS)
def test_exact_comparison_refuses_python_aliases(exact_equal: Any, left: Any, right: Any) -> None:
    assert left == right  # plain equality aliases these records
    assert not exact_equal(left, right)


@pytest.mark.parametrize("exact_equal", HELPERS)
def test_exact_comparison_accepts_identical_records(exact_equal: Any) -> None:
    record = {"schema": "x", "config": {"lr": 0.5, "n": 3, "flags": [True, False], "none": None}}
    assert exact_equal(record, copy.deepcopy(record))
    assert not exact_equal(record, {"schema": "y"})


def _policy() -> ExperientialMemoryPolicy:
    config = ExperientialMemoryConfig(
        capacity=3,
        observation_dim=2,
        key_dim=2,
        action_dim=3,
        outcome_dim=1,
        top_k=2,
        min_neighbors=1,
        distance_scale=0.25,
        min_similarity=0.5,
        min_effective_reliability=0.05,
        max_uncertainty=0.5,
        max_safety_cost=0.5,
        max_age=3,
        staleness_scale=100.0,
        utility_decay=1.0,
        eviction_utility_weight=1.0,
        eviction_recency_weight=1.0,
        recency_scale=10.0,
    )
    return ExperientialMemoryPolicy(ExperientialMemory(config))


def test_experiential_policy_genuine_config_roundtrips() -> None:
    policy = _policy()
    restored = ExperientialMemoryPolicy.from_config(policy.to_config())
    assert restored.to_config() == policy.to_config()


def test_experiential_policy_int_spelled_float_leaf_is_noncanonical() -> None:
    config = _policy().to_config()
    memory = config["memory"]
    assert isinstance(memory, dict)
    memory["utility_decay"] = 1  # int spelling of the 1.0 float leaf
    with pytest.raises(ValueError):
        ExperientialMemoryPolicy.from_config(config)
