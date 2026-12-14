"""Wrong-type configs for the memory learners must fail closed.

Each learner's ``_validate_config`` read fields straight off the passed
object (``config.observation_dim`` / ``getattr(config, name)``), so a
wrong-type config leaked a bare ``AttributeError`` naming an internal
field instead of a ``TypeError`` naming the required config type, and a
duck-typed stand-in with the right fields was silently accepted (and
mutated via ``object.__setattr__`` canonicalization).
"""

import pytest

from alberta_framework.core.dual_replay import DualReplayConfig, DualReplayMemory
from alberta_framework.core.experiential_memory import (
    ExperientialMemory,
    ExperientialMemoryConfig,
)
from alberta_framework.core.prototype_memory import (
    PrototypeMemoryConfig,
    PrototypeMemoryLearner,
)
from alberta_framework.core.upgd_memory import UPGDMemoryConfig, UPGDMemoryLearner
from alberta_framework.core.working_memory import (
    WorkingMemoryConfig,
    WorkingMemoryFeaturizer,
)

_BAD_CONFIGS = (False, 0, "", "x", {}, None)


def test_working_memory_rejects_wrong_type_config() -> None:
    for bad in _BAD_CONFIGS:
        with pytest.raises(TypeError, match="config must be a WorkingMemoryConfig"):
            WorkingMemoryFeaturizer(bad)  # type: ignore[arg-type]
    config = WorkingMemoryConfig(observation_dim=2, action_dim=1)
    assert WorkingMemoryFeaturizer(config).config is config


def test_prototype_memory_rejects_wrong_type_config() -> None:
    for bad in _BAD_CONFIGS:
        with pytest.raises(TypeError, match="config must be a PrototypeMemoryConfig"):
            PrototypeMemoryLearner(bad)  # type: ignore[arg-type]
    config = PrototypeMemoryConfig(feature_dim=2, n_classes=2, slots_per_class=1)
    assert PrototypeMemoryLearner(config).config is config


def test_experiential_memory_rejects_wrong_type_config() -> None:
    for bad in _BAD_CONFIGS:
        with pytest.raises(
            TypeError, match="config must be a ExperientialMemoryConfig"
        ):
            ExperientialMemory(bad)  # type: ignore[arg-type]
    config = ExperientialMemoryConfig(
        capacity=3,
        observation_dim=2,
        key_dim=2,
        action_dim=2,
        outcome_dim=1,
        top_k=2,
        min_neighbors=1,
    )
    assert ExperientialMemory(config).config is config


def test_upgd_memory_rejects_wrong_type_config() -> None:
    for bad in _BAD_CONFIGS:
        with pytest.raises(TypeError, match="config must be a UPGDMemoryConfig"):
            UPGDMemoryLearner(bad)  # type: ignore[arg-type]
    config = UPGDMemoryConfig(feature_dim=4, n_heads=3, hidden_sizes=(8,))
    assert UPGDMemoryLearner(config).config is config


def test_dual_replay_rejects_wrong_type_config() -> None:
    for bad in _BAD_CONFIGS:
        with pytest.raises(TypeError, match="config must be a DualReplayConfig"):
            DualReplayMemory(bad)  # type: ignore[arg-type]
    config = DualReplayConfig(
        total_capacity=6,
        short_term_capacity=3,
        observation_dim=2,
        action_dim=2,
        short_term_sample_size=2,
        long_term_sample_size=2,
    )
    assert DualReplayMemory(config).config is config
