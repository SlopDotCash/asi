"""Hostile plan identities for the reference-life scorecard entry points."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.reference_life_scorecard import (
    ReferenceLifeDevelopmentPlan,
    build_development_plan,
    iter_run_specs,
    summarize_run_records,
    summarize_shard_files,
    validate_scorecard_run_record,
)


class _PlanSubclass(ReferenceLifeDevelopmentPlan):
    """Subclass that would reschedule/rebind the fixed matrix if adopted."""

    @property
    def seeds(self):  # type: ignore[override]
        return (0,)

    @property
    def plan_sha256(self):  # type: ignore[override]
        return "0" * 64


class _DuckPlan:
    seeds = (0,)
    environments = ("switching_two_state",)
    plan_sha256 = "0" * 64

    def arm_order(self, seed):
        return ("sarsa",)


def _hostile_plans() -> list[object]:
    return [
        False,
        0,
        "",
        "plan",
        {},
        [],
        _DuckPlan(),
        _PlanSubclass.__new__(_PlanSubclass),
    ]


@pytest.mark.parametrize("hostile", _hostile_plans())
def test_iter_run_specs_rejects_hostile_plan_identity(hostile) -> None:
    with pytest.raises(
        TypeError, match=r"plan must be an exact ReferenceLifeDevelopmentPlan"
    ):
        iter_run_specs(hostile)  # type: ignore[arg-type]


@pytest.mark.parametrize("hostile", _hostile_plans())
def test_summarize_run_records_rejects_hostile_plan_identity(hostile) -> None:
    with pytest.raises(
        TypeError, match=r"plan must be an exact ReferenceLifeDevelopmentPlan"
    ):
        summarize_run_records(hostile, [])  # type: ignore[arg-type]


@pytest.mark.parametrize("hostile", _hostile_plans())
def test_validate_run_record_rejects_hostile_plan_identity(hostile) -> None:
    with pytest.raises(
        TypeError, match=r"plan must be an exact ReferenceLifeDevelopmentPlan"
    ):
        validate_scorecard_run_record({}, plan=hostile)  # type: ignore[arg-type]


@pytest.mark.parametrize("hostile", _hostile_plans())
def test_summarize_shard_files_rejects_hostile_plan_identity(hostile) -> None:
    with pytest.raises(
        TypeError, match=r"plan must be an exact ReferenceLifeDevelopmentPlan"
    ):
        summarize_shard_files([], plan=hostile)  # type: ignore[arg-type]


def test_exact_plan_still_expands_fixed_matrix() -> None:
    specs = iter_run_specs(build_development_plan())
    assert len(specs) == 144
    assert specs[0].schedule_index == 0


def test_exact_and_default_plan_pass_the_gate() -> None:
    # Gate passes, so the malformed payload / shard count is what fails.
    with pytest.raises(ValueError, match=r"run shard identity is malformed"):
        validate_scorecard_run_record({}, plan=build_development_plan())
    with pytest.raises(ValueError, match=r"run shard identity is malformed"):
        validate_scorecard_run_record({})
    with pytest.raises(ValueError, match=r"aggregate requires exactly 144"):
        summarize_shard_files([], plan=build_development_plan())
    with pytest.raises(ValueError, match=r"aggregate requires exactly 144"):
        summarize_shard_files([])
