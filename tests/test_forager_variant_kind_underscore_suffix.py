"""Forager variant kind underscore suffix."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_an_underscore_suffix_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac_", selection_group="group", config=None)  # type: ignore[arg-type]
