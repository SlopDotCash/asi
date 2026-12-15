"""Forager matrix manifest blank source_execution_mode."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifest,
    ForagerMatrixManifestError,
    ForagerTuningRule,
)


def test_a_blank_source_execution_mode_is_refused() -> None:
    rule = ForagerTuningRule(
        metric="mean_reward",
        direction="maximize",
        statistic="mean",
        confidence=0.95,
        bootstrap_resamples=10,
        bootstrap_seed=1,
    )
    fields = dict(
        schema_version="1", preset=None, stage="tuning", steps=1, seeds=(1,),
        jax_chunk_size=1, seed_batch_size=1, mode=None,
        source_execution_mode=None, metric_evidence_mode=None,
        selection_rule=rule, variants={},
    )
    for value in ("", " ", "\t"):
        with pytest.raises(ForagerMatrixManifestError, match="source_execution_mode"):
            ForagerMatrixManifest(**{**fields, "source_execution_mode": value})  # type: ignore[arg-type]
