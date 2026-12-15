"""Forager manifest empty variants."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifest,
    ForagerTuningRule,
)


def test_an_empty_variants_mapping_is_refused() -> None:
    rule = ForagerTuningRule(metric="mean_reward", direction="maximize", statistic="mean", confidence=0.95, bootstrap_resamples=10, bootstrap_seed=1)
    with pytest.raises(ValueError):
        ForagerMatrixManifest(schema_version="1", preset="p", stage="tuning", steps=1, seeds=(1,), jax_chunk_size=1, seed_batch_size=1, mode="vmap", source_execution_mode="s", metric_evidence_mode="m", selection_rule=rule, variants={})  # type: ignore[arg-type]
