"""Forager variant padded kind."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_padded_kind_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind=" alberta_horde_ac ", selection_group="group", config=None)  # type: ignore[arg-type]
