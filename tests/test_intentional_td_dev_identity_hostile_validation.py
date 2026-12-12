"""Hostile arm/seed identities for the intentional-TD development runner."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.intentional_td_development import run_arm


@pytest.mark.parametrize("hostile_arm", ["nope", "", None, 5, ["intentional"], {"intentional": 1}])
def test_run_arm_rejects_hostile_arm_identity(hostile_arm) -> None:
    with pytest.raises(ValueError, match=r"unknown development arm"):
        run_arm("switching", hostile_arm, 0)


@pytest.mark.parametrize("hostile_seed", [True, -1, 2.5, "0", None, 2**32, [0]])
def test_run_arm_rejects_hostile_seed_identity(hostile_seed) -> None:
    with pytest.raises(ValueError, match=r"seed must be an integer"):
        run_arm("switching", "intentional", hostile_seed)


def test_run_arm_rejects_hostile_environment_identity() -> None:
    with pytest.raises(ValueError, match=r"unknown development environment"):
        run_arm(["switching"], "intentional", 0)


def test_valid_run_arm_still_runs() -> None:
    result = run_arm("switching", "fixed_step", 15610)
    assert result["environment_steps"] == 10_000
    assert result["seed"] == 15610
