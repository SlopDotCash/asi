"""Forager variant selection-group interlinear annotation anchor character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_selection_group_with_interlinear_annotation_anchor_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group="gro\ufff9up", config=None)  # type: ignore[arg-type]
