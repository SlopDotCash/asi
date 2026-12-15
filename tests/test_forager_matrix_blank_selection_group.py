"""Forager matrix blank selection group."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_blank_selection_group_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="selection_group"):
            ForagerMatrixVariant(kind="alberta", selection_group=value, config=None)
