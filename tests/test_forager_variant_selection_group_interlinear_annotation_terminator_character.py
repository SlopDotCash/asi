"""Forager variant selection-group interlinear annotation terminator character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_selection_group_with_interlinear_annotation_terminator_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group="gro\ufffbup", config=None)  # type: ignore[arg-type]
