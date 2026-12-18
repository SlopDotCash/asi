"""Integer-magnitude bounds for matched statistics validators.

Resample counts drive allocation and iteration during result replay, so an
unbounded count lets a credited contract crash validation with ``MemoryError``
or hang it instead of failing closed with ``MatchedStatisticsError``.  Seed
and count integers are likewise bounded (uint64 seeds, protocol-parity
resample caps) so every credited object stays canonically encodable.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from alberta_framework.benchmarks.forager_matched_statistics import (
    BootstrapLowerBound,
    BootstrapSpec,
    HolmDecision,
    LearningMethodScores,
    MatchedStatisticsError,
    PermutationSpec,
    SignFlipResult,
    analyze_matched_scores,
    canonical_payload_sha256,
    holm_adjust,
    paired_sign_flip_test,
)
from tests.test_forager_matched_statistics import EVIDENCE, _contract

pytestmark = pytest.mark.unit

HUGE = 10**5000


def test_bootstrap_resamples_above_cap_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="bootstrap resamples"):
        BootstrapSpec(resamples=2**40, seed=1, confidence=0.95)


def test_monte_carlo_resamples_above_cap_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="Monte Carlo resamples"):
        PermutationSpec(monte_carlo_resamples=2**40, seed=1, familywise_alpha=0.05)


def test_resample_cap_boundary_credits() -> None:
    assert BootstrapSpec(resamples=10_000_000, seed=1, confidence=0.95).resamples == 10_000_000
    assert (
        PermutationSpec(monte_carlo_resamples=10_000_000, seed=1, familywise_alpha=0.05)
        .monte_carlo_resamples
        == 10_000_000
    )


def test_seed_above_uint64_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="unsigned 64-bit"):
        LearningMethodScores(
            method_id="m", seeds=(2**64,), scores=(1.0,), evidence=EVIDENCE
        )


def test_uint64_max_seed_credits_and_digests() -> None:
    method = LearningMethodScores(
        method_id="m", seeds=(2**64 - 1,), scores=(1.0,), evidence=EVIDENCE
    )
    assert len(method.scores_sha256) == 64


def test_sign_flip_huge_counts_refused() -> None:
    draws = HUGE
    with pytest.raises(MatchedStatisticsError):
        SignFlipResult(
            n_pairs=25,
            nonzero_pairs=25,
            observed_mean=1.0,
            mode="monte_carlo",
            extreme_count=draws - 1,
            p_numerator=draws,
            p_denominator=draws + 1,
            p_value=float(Fraction(draws, draws + 1)),
            draws=draws,
            seed=1,
            plus_one_correction=True,
        )


def test_holm_huge_denominator_refused() -> None:
    den = HUGE
    with pytest.raises(MatchedStatisticsError):
        HolmDecision(
            hypothesis_id="h1",
            original_index=0,
            rank=1,
            raw_numerator=den - 1,
            raw_denominator=den,
            adjusted_numerator=den - 1,
            adjusted_denominator=den,
            adjusted_p_value=float(Fraction(den - 1, den)),
            reject=False,
        )


def test_holm_adjust_huge_p_value_refused() -> None:
    with pytest.raises(MatchedStatisticsError):
        holm_adjust(("h1",), ((HUGE - 1, HUGE),), 0.05)


def test_bootstrap_lower_bound_huge_n_pairs_refused() -> None:
    with pytest.raises(MatchedStatisticsError, match="n_pairs"):
        BootstrapLowerBound(
            n_pairs=HUGE,
            estimate=1.0,
            lower_bound=0.5,
            alpha=0.5,
            confidence=0.5,
            resamples=257,
            seed=1,
            distribution_sha256="0" * 64,
        )


def test_genuine_contract_analysis_digest_unchanged() -> None:
    result = analyze_matched_scores(_contract())
    assert canonical_payload_sha256(result.to_payload()).startswith("2a65b1f82a830455")


def _sign_flip(draws: int, *, mode: str, n_pairs: int) -> SignFlipResult:
    if mode == "exact":
        extreme = 3
        return SignFlipResult(
            n_pairs=n_pairs,
            nonzero_pairs=n_pairs,
            observed_mean=1.0,
            mode="exact",
            extreme_count=extreme,
            p_numerator=extreme,
            p_denominator=draws,
            p_value=float(Fraction(extreme, draws)),
            draws=draws,
            seed=1,
            plus_one_correction=False,
        )
    extreme = draws - 1
    return SignFlipResult(
        n_pairs=n_pairs,
        nonzero_pairs=n_pairs,
        observed_mean=1.0,
        mode="monte_carlo",
        extreme_count=extreme,
        p_numerator=extreme + 1,
        p_denominator=draws + 1,
        p_value=float(Fraction(extreme + 1, draws + 1)),
        draws=draws,
        seed=1,
        plus_one_correction=True,
    )


def test_exact_sign_flip_draws_at_enumeration_maximum_credit() -> None:
    # Exact mode enumerates 2**n_pairs assignments with n_pairs <= 20, so
    # 2**20 is the largest genuine exact draw count and stays far below
    # the Monte Carlo resample cap; it must always credit.
    result = _sign_flip(1 << 20, mode="exact", n_pairs=20)
    assert result.draws == 1 << 20


def test_monte_carlo_draws_at_cap_credit_and_above_cap_refused() -> None:
    assert _sign_flip(10_000_000, mode="monte_carlo", n_pairs=25).draws == 10_000_000
    with pytest.raises(MatchedStatisticsError, match="draws"):
        _sign_flip(10_000_001, mode="monte_carlo", n_pairs=25)


def test_exact_replay_at_twenty_pairs_enumerates_all_assignments() -> None:
    differences = tuple(1.0 + (i % 3) * 0.5 for i in range(20))
    result = paired_sign_flip_test(
        differences,
        PermutationSpec(monte_carlo_resamples=32, seed=11, familywise_alpha=0.05),
    )
    assert result.mode == "exact"
    assert result.draws == 1 << 20
    assert result.p_denominator == result.draws


def test_monte_carlo_replay_draws_equal_spec_resamples() -> None:
    differences = tuple(1.0 + (i % 3) * 0.5 for i in range(21))
    result = paired_sign_flip_test(
        differences,
        PermutationSpec(monte_carlo_resamples=64, seed=11, familywise_alpha=0.05),
    )
    assert result.mode == "monte_carlo"
    assert result.draws == 64
    assert result.p_denominator == result.draws + 1
