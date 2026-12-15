"""Forager manifest overlapping tuning and evaluation seeds."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifest,
    ForagerTuningRule,
)


def _rule() -> ForagerTuningRule:
    return ForagerTuningRule(metric="mean_reward", direction="maximize", statistic="mean", confidence=0.95, bootstrap_resamples=10, bootstrap_seed=1)


def test_overlapping_tuning_and_evaluation_seeds_are_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixManifest(schema_version="2.4", preset="field_of_view", stage="tuning", steps=1, seeds=(1,), jax_chunk_size=1, seed_batch_size=1, mode="vmap", source_execution_mode="live_tree_unsealed", metric_evidence_mode="raw_reward_npz_v2", selection_rule=_rule(), variants={"a": None}, tuning_seeds=(1,), evaluation_seeds=(1,))  # type: ignore[arg-type]
