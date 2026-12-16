"""Forager variant kind interlinear annotation separator character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_interlinear_annotation_separator_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\ufffahorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
