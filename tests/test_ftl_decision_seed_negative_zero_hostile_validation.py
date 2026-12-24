"""Hostile negative-zero binding for FTL seed metrics.

Every seed metric is a producer quantity that cannot be negative: MAEs
are means of absolute errors, normalized regrets are means of
non-negative regret ratios, and the oracle pick rate is a mean of
picks, so a genuine zero is always ``+0.0``.  The domain gates in
``_validate_and_extract_seed_vectors`` compared with plain ``<`` /
range checks, under which ``-0.0`` passes, and the bootstrap aggregate
normalizes a respelled seed back to ``+0.0``, so a rehashed ``-0.0``
seed metric validated and minted a second scientific digest for
identical evidence.  These tests refuse the respelling at the gates
while keeping genuine ``+0.0`` evidence valid.
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime

import pytest

from alberta_framework.evaluation.ftl_decision_artifact import (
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
    """Cheap primitive evidence whose sparse_after_b zeros are genuine.

    sparse_after_b carries exact ``+0.0`` regrets, a zero oracle pick
    rate is avoided (picks stay positive), and its reward MAE is an
    exact ``+0.0`` so a single seed can be respelled to ``-0.0``.
    """

    per_seed = (
        _metrics("sparse_untrained", 0.30, 0.30, 0.30, 12, 1.0, 2.0, 0.50),
        _metrics("sparse_after_a1", 0.10025, 0.0005, 0.20, 18, 0.10, 0.50, 0.05),
        _metrics("sparse_after_b", 0.0, 0.0, 0.0, 22, 0.0, 0.25, 0.02),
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


def _scientific(artifact: dict[str, object]) -> dict[str, object]:
    scientific = artifact["scientific_payload"]
    assert isinstance(scientific, dict)
    return scientific


def _rehash(artifact: dict[str, object]) -> None:
    digest = artifact["scientific_digest"]
    assert isinstance(digest, dict)
    digest["sha256"] = scientific_payload_sha256(_scientific(artifact))


def _seed_condition(
    artifact: dict[str, object], condition: str
) -> dict[str, object]:
    summaries = _scientific(artifact)["seed_summaries"]
    assert isinstance(summaries, list)
    first = summaries[0]
    assert isinstance(first, dict)
    conditions = first["conditions"]
    assert isinstance(conditions, dict)
    payload = conditions[condition]
    assert isinstance(payload, dict)
    return payload


def test_genuine_positive_zero_evidence_is_accepted(
    accepted_artifact: dict[str, object],
) -> None:
    assert validate_ftl_decision_artifact(accepted_artifact).accepted


def test_rehashed_negative_zero_reward_mae_is_refused(
    accepted_artifact: dict[str, object],
) -> None:
    tampered = copy.deepcopy(accepted_artifact)
    _seed_condition(tampered, "sparse_after_b")["reward_mae"] = -0.0
    _rehash(tampered)
    validation = validate_ftl_decision_artifact(tampered)
    assert not validation.accepted
    assert any("reward_mae must be non-negative" in e for e in validation.errors)


def test_rehashed_negative_zero_regrets_are_refused(
    accepted_artifact: dict[str, object],
) -> None:
    tampered = copy.deepcopy(accepted_artifact)
    condition = _seed_condition(tampered, "sparse_after_b")
    condition["normalized_regret"] = -0.0
    condition["domain_a_normalized_regret"] = -0.0
    condition["domain_b_normalized_regret"] = -0.0
    _rehash(tampered)
    validation = validate_ftl_decision_artifact(tampered)
    assert not validation.accepted
    assert any(
        "normalized_regret must lie in [0, 1]" in e for e in validation.errors
    )


def test_positive_zero_respelling_control_stays_valid(
    accepted_artifact: dict[str, object],
) -> None:
    control = copy.deepcopy(accepted_artifact)
    condition = _seed_condition(control, "sparse_after_b")
    condition["reward_mae"] = 0.0
    condition["normalized_regret"] = 0.0
    _rehash(control)
    assert validate_ftl_decision_artifact(control).accepted
