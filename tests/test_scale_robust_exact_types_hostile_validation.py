"""Hostile exact-type gate for scale-robust reconstructed-evidence bindings.

The producer emits exact types for primitive phase evidence
(``PhaseWindowRecord`` normalizes squared-error sums to floats and counts
to ints), and the whole scientific payload is digest-covered.  Bare
numeric comparisons credit JSON type aliases that canonical JSON keeps
distinct (``2000`` vs ``2000.0``, ``0.0`` vs ``-0.0``), so a rehashed
alias used to validate under a second digest for identical evidence.
These tests pin the exact producer spellings: every rehashed type-only
mutation must be refused with the existing documented error.
"""

from __future__ import annotations

import copy
import dataclasses
import math

import pytest

from alberta_framework.evaluation.scale_robust_feature import (
    CONDITION_LEGACY,
    CONDITION_NAMES,
    CONDITION_NO_RETENTION,
    CONDITION_PRIMARY,
    EVIDENCE_SEEDS,
    EXPECTED_MEMORY,
    ConditionSeedRecord,
    PhaseWindowRecord,
    ScaleRobustFeatureReport,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    BOOTSTRAP_SEED,
    _exact_finite_float,
    _finite_number,
    _same,
    _window_mean,
    build_evidence_artifact,
    scientific_payload_sha256,
    validate_evidence_artifact,
)
from alberta_framework.streams.gauntlet import SEGMENT_NAMES

pytestmark = pytest.mark.scientific


def _phase(
    phase_index: int,
    *,
    phase_mse: float = 1.0,
    early_mse: float = 1.0,
    tail_mse: float = 1.0,
    asymptotic_mse: float = 1.0,
) -> PhaseWindowRecord:
    return PhaseWindowRecord(
        phase_index=phase_index,
        phase_name=SEGMENT_NAMES[phase_index],
        step_count=3_000,
        nonfinite_steps=0,
        phase_squared_error_sum=phase_mse * 3_000,
        early_squared_error_sum=early_mse * 200,
        early_count=200,
        tail_squared_error_sum=tail_mse * 500,
        tail_count=500,
        asymptotic_squared_error_sum=asymptotic_mse * 1_500,
        asymptotic_count=1_500,
    )


def _phase_program(condition: str) -> tuple[PhaseWindowRecord, ...]:
    parameters: dict[int, dict[str, float]] = {}
    if condition == CONDITION_PRIMARY:
        parameters = {
            2: {"early_mse": 10.0, "tail_mse": 0.5},
            3: {"early_mse": 12.0, "tail_mse": 0.7},
            4: {"early_mse": 1.0, "tail_mse": 0.5},
            5: {"early_mse": 1.5, "tail_mse": 0.6},
            6: {"phase_mse": 8.0, "early_mse": 20.0, "tail_mse": 4.0},
            7: {"asymptotic_mse": 0.05},
            8: {"early_mse": 1.0, "tail_mse": 0.05},
        }
    elif condition == CONDITION_LEGACY:
        parameters = {
            2: {"early_mse": 10.0, "tail_mse": 1.0},
            3: {"early_mse": 12.0, "tail_mse": 2.0},
            4: {"early_mse": 5.0, "tail_mse": 5.0},
            5: {"early_mse": 6.0, "tail_mse": 5.0},
            6: {"phase_mse": 80.0, "early_mse": 120.0, "tail_mse": 40.0},
            7: {"asymptotic_mse": 1.0},
            8: {"early_mse": 5.0, "tail_mse": 10.0},
        }
    elif condition == CONDITION_NO_RETENTION:
        parameters = {
            2: {"early_mse": 10.0, "tail_mse": 0.5},
            3: {"early_mse": 12.0, "tail_mse": 0.8},
            4: {"early_mse": 2.0, "tail_mse": 1.0},
            5: {"early_mse": 2.0, "tail_mse": 1.0},
            6: {"phase_mse": 10.0, "early_mse": 24.0, "tail_mse": 5.0},
            7: {"asymptotic_mse": 0.08},
            8: {"early_mse": 2.0, "tail_mse": 0.5},
        }
    else:
        raise AssertionError(f"unknown synthetic condition: {condition}")
    return tuple(_phase(index, **parameters.get(index, {})) for index in range(len(SEGMENT_NAMES)))


def _pairs(task_c_count: int, task_d_count: int) -> tuple[tuple[int, int], ...]:
    context_pairs = tuple((index, 12) for index in range(task_c_count)) + tuple(
        (index, 13) for index in range(task_d_count)
    )
    filler = tuple(
        (left, right) for left in range(3) for right in range(left + 1, 12)
    )
    return context_pairs + filler[: 24 - len(context_pairs)]


def _condition_pairs(
    condition: str,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
]:
    if condition == CONDITION_PRIMARY:
        return _pairs(8, 8), _pairs(7, 6), _pairs(8, 6)
    if condition == CONDITION_LEGACY:
        return _pairs(1, 1), _pairs(0, 1), _pairs(2, 0)
    if condition == CONDITION_NO_RETENTION:
        return _pairs(6, 5), _pairs(2, 2), _pairs(7, 2)
    raise AssertionError(f"unknown synthetic condition: {condition}")


def _synthetic_report() -> ScaleRobustFeatureReport:
    records = tuple(
        ConditionSeedRecord(
            seed=seed,
            condition=condition,
            phases=_phase_program(condition),
            end_segment_5_active_pairs=_condition_pairs(condition)[0],
            end_segment_7_active_pairs=_condition_pairs(condition)[1],
            final_active_pairs=_condition_pairs(condition)[2],
        )
        for seed in EVIDENCE_SEEDS
        for condition in CONDITION_NAMES
    )
    return ScaleRobustFeatureReport(
        seeds=EVIDENCE_SEEDS,
        records=records,
        memory_by_condition=copy.deepcopy(EXPECTED_MEMORY),
        wall_time_seconds_by_condition={condition: 0.25 for condition in CONDITION_NAMES},
    )


def _zero_window_report() -> ScaleRobustFeatureReport:
    report = _synthetic_report()
    changed_records: list[ConditionSeedRecord] = []
    for record in report.records:
        phases = list(record.phases)
        phases[0] = dataclasses.replace(
            phases[0], early_squared_error_sum=0.0, tail_squared_error_sum=0.0
        )
        phases[1] = dataclasses.replace(
            phases[1], early_squared_error_sum=0.0, tail_squared_error_sum=0.0
        )
        phases[2] = dataclasses.replace(phases[2], phase_squared_error_sum=0.0)
        phases[8] = dataclasses.replace(phases[8], asymptotic_squared_error_sum=0.0)
        changed_records.append(dataclasses.replace(record, phases=tuple(phases)))
    return dataclasses.replace(report, records=tuple(changed_records))


def _rehash(artifact: dict[str, object]) -> None:
    scientific = artifact["scientific_payload"]
    assert isinstance(scientific, dict)
    digest = artifact["content_digest"]
    assert isinstance(digest, dict)
    digest["sha256"] = scientific_payload_sha256(scientific)


def _phase_window(
    artifact: dict[str, object], condition: str, phase_index: int
) -> dict[str, object]:
    scientific = artifact["scientific_payload"]
    assert isinstance(scientific, dict)
    seed_records = scientific["seed_records"]
    assert isinstance(seed_records, list)
    first = seed_records[0]
    assert isinstance(first, dict)
    conditions = first["conditions"]
    assert isinstance(conditions, dict)
    record = conditions[condition]
    assert isinstance(record, dict)
    phases = record["phase_windows"]
    assert isinstance(phases, list)
    phase = phases[phase_index]
    assert isinstance(phase, dict)
    return phase


def _interval(artifact: dict[str, object]) -> dict[str, object]:
    scientific = artifact["scientific_payload"]
    assert isinstance(scientific, dict)
    comparisons = scientific["comparisons"]
    assert isinstance(comparisons, dict)
    comparison = comparisons["primary_minus_legacy_final_savings"]
    assert isinstance(comparison, dict)
    interval = comparison["paired_mean_interval"]
    assert isinstance(interval, dict)
    return interval


@pytest.fixture(scope="module")
def accepted_artifact() -> dict[str, object]:
    return build_evidence_artifact(_synthetic_report())


@pytest.fixture(scope="module")
def zero_window_artifact() -> dict[str, object]:
    return build_evidence_artifact(_zero_window_report())


def test_synthetic_artifacts_validate_and_are_accepted(
    accepted_artifact: dict[str, object],
    zero_window_artifact: dict[str, object],
) -> None:
    for artifact in (accepted_artifact, zero_window_artifact):
        validation = validate_evidence_artifact(artifact)
        assert validation.valid, validation.errors
        assert validation.accepted


@pytest.mark.parametrize(
    ("condition", "phase_index", "key", "value"),
    [
        (CONDITION_PRIMARY, 6, "phase_squared_error_sum", 24000),
        (CONDITION_PRIMARY, 2, "early_squared_error_sum", 2000),
        (CONDITION_PRIMARY, 8, "tail_squared_error_sum", 25),
        (CONDITION_PRIMARY, 7, "asymptotic_squared_error_sum", 75),
        (CONDITION_LEGACY, 2, "early_squared_error_sum", 2000),
        (CONDITION_NO_RETENTION, 5, "tail_squared_error_sum", 500),
        (CONDITION_PRIMARY, 0, "phase_squared_error_sum", 3000),
        (CONDITION_PRIMARY, 5, "asymptotic_squared_error_sum", 1500),
    ],
)
def test_int_spelling_of_producer_float_sum_is_refused(
    accepted_artifact: dict[str, object],
    condition: str,
    phase_index: int,
    key: str,
    value: int,
) -> None:
    changed = copy.deepcopy(accepted_artifact)
    _phase_window(changed, condition, phase_index)[key] = value
    _rehash(changed)
    validation = validate_evidence_artifact(changed)
    assert not validation.valid
    assert any(f"{key} must be finite and non-negative" in error for error in validation.errors)


@pytest.mark.parametrize(
    ("phase_index", "key"),
    [
        (0, "early_squared_error_sum"),
        (1, "tail_squared_error_sum"),
        (2, "phase_squared_error_sum"),
        (8, "asymptotic_squared_error_sum"),
    ],
)
def test_negative_zero_sum_is_refused(
    zero_window_artifact: dict[str, object],
    phase_index: int,
    key: str,
) -> None:
    changed = copy.deepcopy(zero_window_artifact)
    _phase_window(changed, CONDITION_PRIMARY, phase_index)[key] = -0.0
    _rehash(changed)
    validation = validate_evidence_artifact(changed)
    assert not validation.valid
    assert any(f"{key} must be finite and non-negative" in error for error in validation.errors)


@pytest.mark.parametrize(
    ("key", "value", "fragment"),
    [
        ("step_count", 3000.0, "step_count is inconsistent"),
        ("early_count", 200.0, "early_count must equal 200"),
        ("tail_count", 500.0, "tail_count must equal 500"),
        ("asymptotic_count", 1500.0, "asymptotic_count must equal 1500"),
    ],
)
def test_float_spelling_of_producer_int_count_is_refused(
    accepted_artifact: dict[str, object],
    key: str,
    value: float,
    fragment: str,
) -> None:
    changed = copy.deepcopy(accepted_artifact)
    _phase_window(changed, CONDITION_PRIMARY, 2)[key] = value
    _rehash(changed)
    validation = validate_evidence_artifact(changed)
    assert not validation.valid
    assert any(fragment in error for error in validation.errors)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("resamples", 5000.0),
        ("seed", float(BOOTSTRAP_SEED)),
        ("sample_size", 30.0),
    ],
)
def test_float_spelling_of_interval_int_is_refused(
    accepted_artifact: dict[str, object],
    key: str,
    value: float,
) -> None:
    changed = copy.deepcopy(accepted_artifact)
    _interval(changed)[key] = value
    _rehash(changed)
    validation = validate_evidence_artifact(changed)
    assert not validation.valid
    assert any(
        f"paired_mean_interval.{key} is inconsistent" in error
        for error in validation.errors
    )


def test_wrong_value_and_bool_sum_controls_are_refused(
    accepted_artifact: dict[str, object],
) -> None:
    wrong = copy.deepcopy(accepted_artifact)
    _phase_window(wrong, CONDITION_PRIMARY, 2)["early_squared_error_sum"] = 2001.0
    _rehash(wrong)
    validation = validate_evidence_artifact(wrong)
    assert not validation.valid
    assert any(
        "metrics do not match primitive phase/pair records" in error
        for error in validation.errors
    )

    boolean = copy.deepcopy(accepted_artifact)
    _phase_window(boolean, CONDITION_PRIMARY, 2)["early_squared_error_sum"] = True
    _rehash(boolean)
    validation = validate_evidence_artifact(boolean)
    assert not validation.valid
    assert any(
        "early_squared_error_sum must be finite and non-negative" in error
        for error in validation.errors
    )


def test_float_memory_control_is_refused(
    accepted_artifact: dict[str, object],
) -> None:
    changed = copy.deepcopy(accepted_artifact)
    scientific = changed["scientific_payload"]
    assert isinstance(scientific, dict)
    memory = scientific["memory_by_condition"]
    assert isinstance(memory, dict)
    primary_memory = memory[CONDITION_PRIMARY]
    assert isinstance(primary_memory, dict)
    primary_memory["persistent_array_bytes"] = 4164.0
    _rehash(changed)
    validation = validate_evidence_artifact(changed)
    assert not validation.valid
    assert any("must be a non-negative integer" in error for error in validation.errors)


def test_exact_float_gate_and_benign_finite_number_behaviour() -> None:
    assert _exact_finite_float(1.0) == 1.0
    assert _exact_finite_float(-0.0) == 0.0
    assert _exact_finite_float(1) is None
    assert _exact_finite_float(0) is None
    assert _exact_finite_float(True) is None
    assert _exact_finite_float(math.inf) is None
    assert _exact_finite_float(math.nan) is None
    assert _exact_finite_float("1.0") is None  # type: ignore[arg-type]
    # _finite_number keeps its benign int behaviour for operational reads.
    assert _finite_number(1) == 1.0
    assert _finite_number(0) == 0.0
    assert not _same(5000.0, 5000)
    assert not _same(-0.0, 0.0)
    assert _same(5000, 5000)
    # _window_mean reads the same digest-bound sums as _validate_phase, so
    # it refuses the same non-producer spellings instead of crediting a
    # mean from them: a negative or negative-zero squared-error sum.
    assert _window_mean({"s": 2000.0, "c": 200}, "s", "c") == 10.0
    assert _window_mean({"s": 0.0, "c": 200}, "s", "c") == 0.0
    assert _window_mean({"s": -0.0, "c": 200}, "s", "c") is None
    assert _window_mean({"s": -2000.0, "c": 200}, "s", "c") is None
