"""Forager variant kind tag percent sign character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_tag_percent_sign_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\U000e0025horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
