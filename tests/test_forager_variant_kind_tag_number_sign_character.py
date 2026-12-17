"""Forager variant kind tag number sign character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_tag_number_sign_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\U000e0023horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
