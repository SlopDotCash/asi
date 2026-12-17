"""Forager variant kind tag dollar sign character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_tag_dollar_sign_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\U000e0024horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
