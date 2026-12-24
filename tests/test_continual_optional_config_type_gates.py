"""Optional config/thresholds in continual evaluations must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.continual_ia import (
    ContinualIAConfig,
    IAAcceptanceThresholds,
    condition_controller_budgets,
    evaluate_ia_acceptance,
    run_continual_ia_benchmark,
)
from alberta_framework.evaluation.continual_multiagent import (
    AcceptanceThresholds,
    ContinualMultiAgentConfig,
    evaluate_acceptance,
    run_continual_multiagent_benchmark,
)

pytestmark = pytest.mark.unit

BAD = [False, 0, "", "x", {}]


@pytest.mark.parametrize("bad", BAD)
def test_continual_ia_rejects_wrong_type_optional_config(bad: object) -> None:
    with pytest.raises(TypeError, match="config must be a ContinualIAConfig"):
        condition_controller_budgets(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="config must be a ContinualIAConfig"):
        run_continual_ia_benchmark(config=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BAD)
def test_continual_ia_rejects_wrong_type_optional_thresholds(bad: object) -> None:
    # Thresholds are gated before the aggregate is dereferenced.
    with pytest.raises(TypeError, match="thresholds must be an IAAcceptanceThresholds"):
        evaluate_ia_acceptance(None, thresholds=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="thresholds must be an IAAcceptanceThresholds"):
        run_continual_ia_benchmark(thresholds=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BAD)
def test_continual_multiagent_rejects_wrong_type_optional_config(bad: object) -> None:
    with pytest.raises(TypeError, match="config must be a ContinualMultiAgentConfig"):
        run_continual_multiagent_benchmark(config=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", BAD)
def test_continual_multiagent_rejects_wrong_type_optional_thresholds(bad: object) -> None:
    with pytest.raises(TypeError, match="thresholds must be an AcceptanceThresholds"):
        evaluate_acceptance(None, thresholds=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="thresholds must be an AcceptanceThresholds"):
        run_continual_multiagent_benchmark(thresholds=bad)  # type: ignore[arg-type]


def test_continual_cross_typed_config_and_thresholds_are_rejected() -> None:
    with pytest.raises(TypeError, match="config must be a ContinualIAConfig"):
        condition_controller_budgets(IAAcceptanceThresholds())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="thresholds must be an AcceptanceThresholds"):
        evaluate_acceptance(None, thresholds=ContinualMultiAgentConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="config must be a ContinualMultiAgentConfig"):
        run_continual_multiagent_benchmark(config=AcceptanceThresholds())  # type: ignore[arg-type]


def test_continual_ia_valid_and_default_config_still_work() -> None:
    assert condition_controller_budgets(ContinualIAConfig())
    assert condition_controller_budgets()
