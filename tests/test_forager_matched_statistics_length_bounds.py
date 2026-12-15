"""Vector and family length bounds for matched statistics validators.

Replay cost scales with the paired-observation count and the secondary
family size, and every credited contract's canonical result must stay
inside the loader's byte and node bounds.  Unbounded tuple lengths let a
credited contract hang replay validation or produce a result its own
canonical loader refuses, instead of failing closed with
``MatchedStatisticsError``.  The bounds mirror the sibling protocol and
evidence caps (4,096 seeds, 256 candidates, 64 hypotheses), so every
protocol-built contract is unaffected.
"""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_statistics import (
    BootstrapSpec,
    ComparisonSpec,
    DescriptiveDiagnosticScores,
    LearningMethodScores,
    MatchedComparisonContract,
    MatchedStatisticsError,
    PermutationSpec,
    analyze_matched_scores,
    canonical_payload_sha256,
    holm_adjust,
    load_canonical_result,
    PRIMARY_BOOTSTRAP_IMPLEMENTATION_SHA256,
    SECONDARY_SIGN_FLIP_HOLM_IMPLEMENTATION_SHA256,
)
from tests.test_forager_matched_statistics import EVIDENCE, _contract

pytestmark = pytest.mark.unit


def _method(method_id: str, n: int, base: float = 1.0) -> LearningMethodScores:
    return LearningMethodScores(
        method_id=method_id,
        seeds=tuple(range(n)),
        scores=tuple(base + (i % 7) * 0.01 for i in range(n)),
        evidence=EVIDENCE,
    )


def _length_contract(
    methods: tuple[LearningMethodScores, ...],
    primary: ComparisonSpec,
    secondaries: tuple[ComparisonSpec, ...] = (),
) -> MatchedComparisonContract:
    return MatchedComparisonContract(
        methods=methods,
        primary_comparison=primary,
        secondary_comparisons=secondaries,
        fixed_descriptive_diagnostics=(),
        bootstrap=BootstrapSpec(resamples=32, seed=7, confidence=0.95),
        permutation=PermutationSpec(monte_carlo_resamples=32, seed=11, familywise_alpha=0.05),
        primary_margin=0.0,
        primary_analysis_implementation_sha256=PRIMARY_BOOTSTRAP_IMPLEMENTATION_SHA256,
        secondary_analysis_implementation_sha256=SECONDARY_SIGN_FLIP_HOLM_IMPLEMENTATION_SHA256,
    )


def test_paired_observations_above_cap_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="at most 4096"):
        _method("oversized", 4097)


def test_paired_observation_cap_boundary_credits() -> None:
    assert _method("boundary", 4096).method_id == "boundary"


def test_methods_above_cap_refused() -> None:
    methods = tuple(_method(f"m{i}", 25) for i in range(257))
    with pytest.raises(MatchedStatisticsError, match="methods must contain at most 256"):
        _length_contract(methods, ComparisonSpec("h0", "m0", "m1"))


def test_secondary_comparisons_above_cap_refused() -> None:
    methods = tuple(_method(f"m{i}", 25) for i in range(13))
    pairs = [(x, y) for x in range(13) for y in range(x + 1, 13) if (x, y) != (0, 1)]
    secondaries = tuple(
        ComparisonSpec(f"h{i + 1}", f"m{a}", f"m{b}") for i, (a, b) in enumerate(pairs[:65])
    )
    with pytest.raises(MatchedStatisticsError, match="secondary_comparisons must contain at most 64"):
        _length_contract(methods, ComparisonSpec("h0", "m0", "m1"), secondaries)


def test_secondary_cap_boundary_credits() -> None:
    methods = tuple(_method(f"m{i}", 25) for i in range(13))
    pairs = [(x, y) for x in range(13) for y in range(x + 1, 13) if (x, y) != (0, 1)]
    secondaries = tuple(
        ComparisonSpec(f"h{i + 1}", f"m{a}", f"m{b}") for i, (a, b) in enumerate(pairs[:64])
    )
    contract = _length_contract(methods, ComparisonSpec("h0", "m0", "m1"), secondaries)
    assert len(contract.secondary_comparisons) == 64


def test_exclusion_reasons_above_cap_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="exclusion_reasons must contain at most 64"):
        DescriptiveDiagnosticScores(
            candidate_id="diag",
            seeds=(1, 2),
            scores=(1.0, 2.0),
            exclusion_reasons=tuple(f"reason_{i}" for i in range(65)),
        )


def test_holm_family_above_cap_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="hypothesis_ids must contain at most 64"):
        holm_adjust(
            tuple(f"h{i}" for i in range(65)),
            tuple((1, 100) for _ in range(65)),
            0.05,
        )


def test_holm_family_cap_boundary_credits() -> None:
    decisions = holm_adjust(
        tuple(f"h{i}" for i in range(64)),
        tuple((1, 100) for _ in range(64)),
        0.05,
    )
    assert len(decisions) == 64


def test_boundary_contract_result_round_trips_through_canonical_loader() -> None:
    contract = _length_contract(
        (_method("a", 4096, 2.0), _method("b", 4096, 1.0)),
        ComparisonSpec("h0", "a", "b"),
    )
    result = analyze_matched_scores(contract)
    loaded = load_canonical_result(result.canonical_json(), contract)
    assert loaded.payload_sha256 == result.payload_sha256


def test_genuine_contract_analysis_digest_unchanged() -> None:
    digest = canonical_payload_sha256(analyze_matched_scores(_contract()).to_payload())
    assert digest.startswith("2a65b1f82a830455")
