"""Forager variant unknown kind."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerMatrixVariant,
)


def test_an_unknown_variant_kind_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerMatrixVariant(kind="bogus", selection_group="g", config=None)  # type: ignore[arg-type]
