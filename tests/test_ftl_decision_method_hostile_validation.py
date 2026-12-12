"""Host-side hostile-input gates for FTL decision-fidelity entry points."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.ftl_decision_fidelity import (
    DecisionFidelityConfig,
    evaluate_sparse_snapshot,
    fixed_action_sequence_menu,
    precompute_decision_probes,
    predict_sparse_probe_rollouts,
    run_ftl_decision_fidelity_evaluation,
)

pytestmark = pytest.mark.unit

_HOSTILE_CONFIGS = [None, 5, "config", {}, [], False]


@pytest.mark.parametrize("config", _HOSTILE_CONFIGS)
def test_fixed_action_sequence_menu_rejects_non_config(config: object) -> None:
    with pytest.raises(ValueError, match="config"):
        fixed_action_sequence_menu(config)  # type: ignore[arg-type]


@pytest.mark.parametrize("config", _HOSTILE_CONFIGS)
def test_precompute_decision_probes_rejects_non_config(config: object) -> None:
    with pytest.raises(ValueError, match="config"):
        precompute_decision_probes(config, seed=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("config", [5, "config", {}, [], False])
def test_run_evaluation_rejects_non_config(config: object) -> None:
    with pytest.raises(ValueError, match="config"):
        run_ftl_decision_fidelity_evaluation(config=config, seeds=(0,))  # type: ignore[arg-type]


@pytest.mark.parametrize("config", _HOSTILE_CONFIGS)
def test_predict_sparse_probe_rollouts_rejects_non_config(config: object) -> None:
    with pytest.raises(ValueError, match="config"):
        predict_sparse_probe_rollouts(None, None, None, config)  # type: ignore[arg-type]


@pytest.mark.parametrize("probes", [None, 5, "probes", {}])
def test_predict_sparse_probe_rollouts_rejects_non_probes(probes: object) -> None:
    with pytest.raises(ValueError, match="probes"):
        predict_sparse_probe_rollouts(
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            probes,  # type: ignore[arg-type]
            DecisionFidelityConfig(),
        )


@pytest.mark.parametrize("condition", [None, 5, "", b"a1"])
def test_evaluate_sparse_snapshot_rejects_non_condition(condition: object) -> None:
    with pytest.raises(ValueError, match="condition"):
        evaluate_sparse_snapshot(
            condition,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            DecisionFidelityConfig(),
        )


def test_fixed_action_sequence_menu_accepts_real_config() -> None:
    config = DecisionFidelityConfig()
    menu = fixed_action_sequence_menu(config)
    assert menu.shape == (len(config.menu_amplitudes), config.horizon, 1)
