"""Forager variant kind vertical tab."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_a_vertical_tab_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\vhorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
