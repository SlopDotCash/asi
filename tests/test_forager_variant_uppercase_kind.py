"""Forager variant uppercase kind."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_an_uppercase_variant_kind_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="ALBERTA_HORDE_AC", selection_group="group", config=None)  # type: ignore[arg-type]
