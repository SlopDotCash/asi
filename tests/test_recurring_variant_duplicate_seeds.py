import pytest

from alberta_framework.recurring_feature_gate import (
    RecurringFeatureSeedEvidence,
    RecurringFeatureVariantEvidence,
)


def _seed(seed: int) -> RecurringFeatureSeedEvidence:
    return RecurringFeatureSeedEvidence(
        seed=seed,
        final_heldout_nmse=(0.1,),
        active_pairs=(),
        candidate_pairs=(),
        phase_evidence=(),
        task_recovery=(),
        steps_seen=0,
    )


def test_variant_rejects_duplicate_seed_evidence() -> None:
    with pytest.raises(ValueError, match="seed identities must be unique"):
        RecurringFeatureVariantEvidence(
            name="retained",
            utility_retention_decay=0.999,
            seeds=(_seed(1), _seed(1)),
        )


def test_variant_accepts_distinct_seeds() -> None:
    variant = RecurringFeatureVariantEvidence(
        name="retained",
        utility_retention_decay=0.999,
        seeds=(_seed(1), _seed(2)),
    )
    assert [seed.seed for seed in variant.seeds] == [1, 2]
