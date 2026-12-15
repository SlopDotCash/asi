"""Forager variant padded selection_group."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerMatrixVariant,
)


def test_a_padded_selection_group_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group=" g ", config=object())  # type: ignore[arg-type]
