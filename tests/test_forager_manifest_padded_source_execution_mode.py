"""Forager matrix manifest a_padded_source_execution_mode_is_refused."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifest,
    ForagerMatrixManifestError,
    ForagerTuningRule,
)


def _fields() -> dict:
    rule = ForagerTuningRule(
        metric="mean_reward", direction="maximize", statistic="mean",
        confidence=0.95, bootstrap_resamples=10, bootstrap_seed=1,
    )
    return dict(
        schema_version="1", preset="p", stage="tuning", steps=1, seeds=(1,),
        jax_chunk_size=1, seed_batch_size=1, mode="m",
        source_execution_mode="s", metric_evidence_mode="e",
        selection_rule=rule, variants={"v": object()},
    )


def test_a_padded_source_execution_mode_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerMatrixManifest(**{**_fields(), "source_execution_mode": " s "})  # type: ignore[arg-type]
