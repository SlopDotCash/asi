"""Blank experiment config names must not become nameless run records."""

from __future__ import annotations

import pytest

from alberta_framework.core.learners import LinearLearner
from alberta_framework.streams.synthetic import RandomWalkStream
from alberta_framework.utils.experiments import ExperimentConfig, SingleRunResult

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("blank", ["", " ", "\t\n"])
def test_blank_experiment_config_name_is_refused(blank: str) -> None:
    with pytest.raises(ValueError, match="name must be a non-blank exact string"):
        ExperimentConfig(
            name=blank,
            learner_factory=LinearLearner,
            stream_factory=lambda: RandomWalkStream(feature_dim=2),
            num_steps=2,
        )


@pytest.mark.parametrize("blank", ["", " ", "\t\n"])
def test_blank_single_run_config_name_is_refused(blank: str) -> None:
    with pytest.raises(
        ValueError, match="config_name must be a non-blank exact string"
    ):
        SingleRunResult(
            config_name=blank,
            seed=0,
            metrics_history=[{"squared_error": 1.0}],
            final_state=LinearLearner().init(2),
        )


def test_nonblank_config_names_are_unchanged() -> None:
    config = ExperimentConfig(
        name="candidate",
        learner_factory=LinearLearner,
        stream_factory=lambda: RandomWalkStream(feature_dim=2),
        num_steps=2,
    )
    result = SingleRunResult(
        config_name="candidate",
        seed=0,
        metrics_history=[{"squared_error": 1.0}],
        final_state=LinearLearner().init(2),
    )
    assert config.name == "candidate"
    assert result.config_name == "candidate"
    with pytest.raises(ValueError, match="non-blank"):
        config._replace(name=" ")
