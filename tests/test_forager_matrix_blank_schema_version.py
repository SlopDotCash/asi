"""Forager matrix blank manifest schema_version."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixManifest


def test_a_blank_schema_version_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="schema_version"):
            ForagerMatrixManifest(
                schema_version=value,
                preset=None,  # type: ignore[arg-type]
                stage="tuning",
                steps=1,
                seeds=(1,),
                jax_chunk_size=1,
                seed_batch_size=1,
                mode=None,  # type: ignore[arg-type]
                source_execution_mode=None,  # type: ignore[arg-type]
                metric_evidence_mode=None,  # type: ignore[arg-type]
                selection_rule=None,  # type: ignore[arg-type]
                variants={},
            )
