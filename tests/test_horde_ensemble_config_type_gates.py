"""Required-config type gates for StackedLinearHorde and the recurrent ensemble."""

import pytest

from alberta_framework.core.recurrent_latent_world_model_ensemble import (
    RecurrentLatentWorldModelEnsemble,
    RecurrentLatentWorldModelEnsembleConfig,
)
from alberta_framework.core.stacked_horde import StackedHordeConfig, StackedLinearHorde

BAD_CONFIGS = [False, 0, "", "x", {}, None]


@pytest.mark.parametrize("bad", BAD_CONFIGS)
def test_stacked_linear_horde_rejects_wrong_type_config(bad: object) -> None:
    with pytest.raises(TypeError, match="exact StackedHordeConfig"):
        StackedLinearHorde(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BAD_CONFIGS)
def test_recurrent_ensemble_rejects_wrong_type_config(bad: object) -> None:
    with pytest.raises(
        TypeError, match="exact RecurrentLatentWorldModelEnsembleConfig"
    ):
        RecurrentLatentWorldModelEnsemble(bad)  # type: ignore[arg-type]


def test_valid_configs_still_construct() -> None:
    horde_config = StackedHordeConfig(
        n_demons=2,
        feature_dim=3,
        gammas=(0.9, 0.9),
        lamdas=(0.5, 0.5),
        cumulant_indices=(0, 1),
    )
    assert StackedLinearHorde(horde_config).config is horde_config

    ensemble_config = RecurrentLatentWorldModelEnsembleConfig(
        observation_dim=2,
        n_actions=2,
        latent_dim=3,
        ensemble_size=3,
        learning_rate=0.01,
        bootstrap_probability=0.8,
        uncertainty_warmup_steps=1,
        max_updates=8,
    )
    assert RecurrentLatentWorldModelEnsemble(ensemble_config).config is ensemble_config
