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
