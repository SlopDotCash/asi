"""Forager matrix variant blank kind."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerMatrixVariant,
)


def test_a_blank_kind_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ForagerMatrixManifestError, match="kind"):
            ForagerMatrixVariant(
                kind=value,  # type: ignore[arg-type]
                selection_group="group",
                config=None,  # type: ignore[arg-type]
            )
