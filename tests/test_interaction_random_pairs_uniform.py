"""Distribution tests for random interaction-feature pairs."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.interaction_features import FixedBudgetInteractionLearner

pytestmark = pytest.mark.unit


def test_random_pairs_with_squares_are_uniform_over_canonical_pairs() -> None:
    """Square pairs must not be half as likely as off-diagonal pairs.

    For two input coordinates the canonical pair space is
    ``{(0, 0), (0, 1), (1, 1)}``. Sampling both coordinates independently
    and then canonicalizing gives the off-diagonal pair probability 1/2 and
    each square probability 1/4, so the random generator systematically
    under-samples squares even though they are ordinary members of the pair
    space used by the all-pairs candidate strategy.
    """
    learner = FixedBudgetInteractionLearner(
        n_features=1,
        n_tasks=1,
        include_squares=True,
    )
    sample_count = 60_000
    left, right = learner._random_pairs(jr.key(0), sample_count, feature_dim=2)

    for expected_left, expected_right in ((0, 0), (0, 1), (1, 1)):
        observed = int(
            jnp.sum((left == expected_left) & (right == expected_right))
        )
        assert observed / sample_count == pytest.approx(1.0 / 3.0, abs=0.01)
