"""Hostile exact-type binding for FTL decision-fidelity evidence.

``_compare_structure`` binds claimed scientific-payload values to the
reconstructed expectations.  Its bool, None, str, and int branches are
type-exact, but the float branch went through ``_numbers_match`` ->
``_finite_number``, which accepts int and float alike and compares with
``==``; per-seed primitive metrics were parsed the same way in
``_validate_and_extract_seed_vectors``.  A JSON ``1`` therefore credited
against a reconstructed ``1.0`` and ``-0.0`` against ``0.0``, even though
the producer emits exact floats and the payload sits inside
``$.scientific_payload``, which the SHA-256 digest covers with canonical
JSON where ``1``, ``1.0``, and ``-0.0`` serialize distinctly.  Each alias
minted a second digest for identical evidence.

These tests rehash type-only mutations of a valid synthetic artifact, so
only the exact-type binding can refuse them.  Every mutated value is
integral (``1.0``, ``2.0``, ``3.0``, ``0.0``) so the alias is genuinely
value-preserving and the unpatched validator credits it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from alberta_framework.evaluation.ftl_decision_artifact import (
    _compare_structure,
    build_ftl_decision_artifact,
    scientific_payload_sha256,
    validate_ftl_decision_artifact,
)
from alberta_framework.evaluation.ftl_decision_fidelity import (
    CONDITION_NAMES,
    EVIDENCE_SEEDS,
    DecisionFidelityConfig,
    DecisionFidelityReport,
    DecisionMetrics,
    SeedDecisionResult,
)

pytestmark = pytest.mark.scientific


def _as_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return value


def _as_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return value


def _scientific(artifact: dict[str, object]) -> dict[str, object]:
    return _as_dict(artifact["scientific_payload"])


def _rehash(artifact: dict[str, object]) -> None:
    digest = _as_dict(artifact["scientific_digest"])
    digest["sha256"] = scientific_payload_sha256(_scientific(artifact))


def _metrics(
    condition: str,
    normalized_regret: float,
    domain_a: float,
    domain_b: float,
    oracle_picks: int,
    reward_mae: float,
    return_mae: float,
    normalized_return_mae: float,
) -> DecisionMetrics:
    assert normalized_regret == pytest.approx(0.5 * (domain_a + domain_b))
    return DecisionMetrics(
        condition=condition,
        normalized_regret=normalized_regret,
        domain_a_normalized_regret=domain_a,
        domain_b_normalized_regret=domain_b,
        oracle_pick_rate=oracle_picks / 24.0,
        reward_mae=reward_mae,
        return_mae=return_mae,
        normalized_return_mae=normalized_return_mae,
    )


def _synthetic_report() -> DecisionFidelityReport:
    per_seed = (
        _metrics("sparse_untrained", 0.30, 0.30, 0.30, 12, 1.0, 2.0, 0.50),
        _metrics("sparse_after_a1", 0.10025, 0.0005, 0.20, 18, 0.10, 0.50, 0.05),
        _metrics("sparse_after_b", 0.001, 0.001, 0.001, 22, 0.05, 0.25, 0.02),
        _metrics("sparse_after_a2", 0.00075, 0.0005, 0.001, 23, 0.045, 0.22, 0.018),
        _metrics("linear_after_a1", 0.0775, 0.005, 0.15, 18, 0.60, 2.80, 0.25),
        _metrics("linear_after_b", 0.04, 0.04, 0.04, 19, 0.50, 2.50, 0.20),
        _metrics("linear_after_a2", 0.03, 0.03, 0.03, 20, 0.45, 2.20, 0.18),
    )
    assert tuple(metric.condition for metric in per_seed) == CONDITION_NAMES
    return DecisionFidelityReport(
        config=DecisionFidelityConfig(),
        seeds=EVIDENCE_SEEDS,
        seed_results=tuple(
            SeedDecisionResult(seed=seed, metrics=per_seed) for seed in EVIDENCE_SEEDS
        ),
        aggregates=(),
        comparisons=(),
    )


@pytest.fixture(scope="module")
def accepted_artifact() -> dict[str, object]:
    return build_ftl_decision_artifact(
        _synthetic_report(),
        evaluation_wall_seconds=7.5,
        generated_at=datetime(2026, 7, 30, 12, 0, tzinfo=UTC),
    )


def _seed_condition(artifact: dict[str, object], condition: str) -> dict[str, object]:
    first = _as_dict(_as_list(_scientific(artifact)["seed_summaries"])[0])
    return _as_dict(_as_dict(first["conditions"])[condition])


def _aggregate_interval(
    artifact: dict[str, object], condition: str, field: str
) -> dict[str, object]:
    aggregate = _as_dict(_scientific(artifact)["aggregate"])
    conditions = _as_dict(aggregate["conditions"])
    return _as_dict(_as_dict(conditions[condition])[field])


def _check(artifact: dict[str, object], name: str) -> dict[str, object]:
    acceptance = _as_dict(_scientific(artifact)["acceptance"])
    for raw_check in _as_list(acceptance["checks"]):
        check = _as_dict(raw_check)
        if check["name"] == name:
            return check
    raise AssertionError(f"check {name} not found")


def _mutate_seed_reward_mae_int(artifact: dict[str, object]) -> None:
    _seed_condition(artifact, "sparse_untrained")["reward_mae"] = 1


def _mutate_seed_return_mae_int(artifact: dict[str, object]) -> None:
    _seed_condition(artifact, "sparse_untrained")["return_mae"] = 2


def _mutate_aggregate_estimate_int(artifact: dict[str, object]) -> None:
    _aggregate_interval(artifact, "sparse_untrained", "reward_mae")["estimate"] = 1


def _mutate_config_prediction_clip_int(artifact: dict[str, object]) -> None:
    _as_dict(_scientific(artifact)["configuration"])["prediction_clip"] = 3


def _mutate_config_menu_amplitude_int(artifact: dict[str, object]) -> None:
    configuration = _as_dict(_scientific(artifact)["configuration"])
    _as_list(configuration["menu_amplitudes"])[2] = 0


def _mutate_config_menu_amplitude_negzero(artifact: dict[str, object]) -> None:
    configuration = _as_dict(_scientific(artifact)["configuration"])
    _as_list(configuration["menu_amplitudes"])[2] = -0.0


def _mutate_threshold_int(artifact: dict[str, object]) -> None:
    _as_dict(_scientific(artifact)["thresholds"])["minimum_sparse_domain_a_recovery"] = 0


def _mutate_threshold_negzero(artifact: dict[str, object]) -> None:
    _as_dict(_scientific(artifact)["thresholds"])["minimum_sparse_domain_a_recovery"] = -0.0


def _mutate_check_threshold_int(artifact: dict[str, object]) -> None:
    _check(artifact, "sparse_domain_a_recovery_after_a2")["threshold"] = 0


def _mutate_check_threshold_negzero(artifact: dict[str, object]) -> None:
    _check(artifact, "sparse_domain_a_recovery_after_a2")["threshold"] = -0.0


_CASES: tuple[tuple[str, Callable[[dict[str, object]], None], str], ...] = (
    (
        "seed-int-reward-mae",
        _mutate_seed_reward_mae_int,
        "seed_summaries[0].conditions.sparse_untrained.reward_mae must be finite",
    ),
    (
        "seed-int-return-mae",
        _mutate_seed_return_mae_int,
        "seed_summaries[0].conditions.sparse_untrained.return_mae must be finite",
    ),
    (
        "aggregate-int-estimate",
        _mutate_aggregate_estimate_int,
        "scientific_payload.aggregate.conditions.sparse_untrained.reward_mae.estimate "
        "does not match reconstructed evidence",
    ),
    (
        "config-int-prediction-clip",
        _mutate_config_prediction_clip_int,
        "scientific_payload.configuration.prediction_clip "
        "does not match reconstructed evidence",
    ),
    (
        "config-int-menu-amplitude",
        _mutate_config_menu_amplitude_int,
        "scientific_payload.configuration.menu_amplitudes[2] "
        "does not match reconstructed evidence",
    ),
    (
        "config-negzero-menu-amplitude",
        _mutate_config_menu_amplitude_negzero,
        "scientific_payload.configuration.menu_amplitudes[2] "
        "does not match reconstructed evidence",
    ),
    (
        "threshold-int-zero",
        _mutate_threshold_int,
        "scientific_payload.thresholds.minimum_sparse_domain_a_recovery "
        "does not match reconstructed evidence",
    ),
    (
        "threshold-negzero",
        _mutate_threshold_negzero,
        "scientific_payload.thresholds.minimum_sparse_domain_a_recovery "
        "does not match reconstructed evidence",
    ),
    (
        "check-int-threshold",
        _mutate_check_threshold_int,
        "does not match reconstructed evidence",
    ),
    (
        "check-negzero-threshold",
        _mutate_check_threshold_negzero,
        "does not match reconstructed evidence",
    ),
)


@pytest.mark.parametrize(
    ("mutate", "expected_error"),
    [(mutate, error) for _name, mutate, error in _CASES],
    ids=[name for name, _mutate, _error in _CASES],
)
def test_rehashed_type_aliases_fail_exact_binding(
    accepted_artifact: dict[str, object],
    mutate: Callable[[dict[str, object]], None],
    expected_error: str,
) -> None:
    tampered = copy.deepcopy(accepted_artifact)
    mutate(tampered)
    _rehash(tampered)

    validation = validate_ftl_decision_artifact(tampered)
    assert not validation.valid
    assert not validation.accepted
    assert any(expected_error in error for error in validation.errors)


def test_exact_producer_artifact_remains_valid(
    accepted_artifact: dict[str, object],
) -> None:
    validation = validate_ftl_decision_artifact(copy.deepcopy(accepted_artifact))
    assert validation.valid
    assert validation.accepted
    assert validation.errors == ()


def test_wrong_float_value_still_fails_reconstruction(
    accepted_artifact: dict[str, object],
) -> None:
    tampered = copy.deepcopy(accepted_artifact)
    _aggregate_interval(tampered, "sparse_untrained", "reward_mae")["estimate"] = 0.5
    _rehash(tampered)

    validation = validate_ftl_decision_artifact(tampered)
    assert not validation.valid
    assert any("reconstructed evidence" in error for error in validation.errors)


@pytest.mark.parametrize(
    ("actual", "expected", "matches"),
    [
        (1.0, 1.0, True),
        (0.0, 0.0, True),
        (-0.0, -0.0, True),
        (1, 1.0, False),
        (0, 0.0, False),
        (-0.0, 0.0, False),
        (0.0, -0.0, False),
        (True, 1.0, False),
        (0.5, 1.0, False),
        (float("inf"), 1.0, False),
        (float("nan"), 1.0, False),
    ],
)
def test_compare_structure_float_branch_requires_exact_producer_float(
    actual: object, expected: float, matches: bool
) -> None:
    errors: list[str] = []
    _compare_structure(actual, expected, "scientific_payload.aggregate.estimate", errors)
    assert (not errors) is matches
    if not matches:
        assert errors == [
            "scientific_payload.aggregate.estimate does not match reconstructed evidence"
        ]
