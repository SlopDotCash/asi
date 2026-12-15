"""Forager matrix manifest blank variant name."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifest,
    ForagerMatrixManifestError,
    ForagerTuningRule,
)


def test_a_blank_variant_name_is_refused() -> None:
    rule = ForagerTuningRule(
        metric="mean_reward",
        direction="maximize",
        statistic="mean",
        confidence=0.95,
        bootstrap_resamples=10,
        bootstrap_seed=1,
    )
    for value in ("", " ", "\t"):
        with pytest.raises(ForagerMatrixManifestError, match="variant names"):
            ForagerMatrixManifest(
                schema_version="1",
                preset=None,  # type: ignore[arg-type]
                stage="tuning",
                steps=1,
                seeds=(1,),
                jax_chunk_size=1,
                seed_batch_size=1,
                mode=None,  # type: ignore[arg-type]
                source_execution_mode=None,  # type: ignore[arg-type]
                metric_evidence_mode=None,  # type: ignore[arg-type]
                selection_rule=rule,
                variants={value: None},  # type: ignore[dict-item]
            )
