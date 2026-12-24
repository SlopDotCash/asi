"""validate_result must replay arm metrics, not only check receipt arithmetic."""

from __future__ import annotations

import dataclasses

import pytest

from alberta_framework.benchmarks.ftl_online_agent_development import (
    FROZEN_SEEDS,
    run_development_lane,
    validate_result,
)

pytestmark = pytest.mark.integration


def test_validate_result_rejects_forged_task_returns_with_exact_receipts() -> None:
    result = run_development_lane(seed=FROZEN_SEEDS[0], steps_per_task=1, planning_horizon=1)
    forged_arm = dataclasses.replace(
        result.arms[0],
        task_returns=tuple(value + 1.0 for value in result.arms[0].task_returns),
    )
    forged = dataclasses.replace(result, arms=(forged_arm, *result.arms[1:]))
    with pytest.raises(ValueError, match="deterministic replay mismatch"):
        validate_result(forged)


def test_validate_result_rejects_forged_prequential_errors_with_exact_receipts() -> None:
    result = run_development_lane(seed=FROZEN_SEEDS[0], steps_per_task=1, planning_horizon=1)
    forged_arm = dataclasses.replace(
        result.arms[1],
        prequential_squared_errors=tuple(
            value + 1.0 for value in result.arms[1].prequential_squared_errors
        ),
    )
    forged = dataclasses.replace(
        result, arms=(result.arms[0], forged_arm, result.arms[2])
    )
    with pytest.raises(ValueError, match="deterministic replay mismatch"):
        validate_result(forged)
