"""Bounded container preflight blank labels."""

from __future__ import annotations

import pytest

from alberta_framework._bounded_containers import require_bounded_container_tree


def _leaf(value: object) -> None:
    return None


def test_a_blank_name_or_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="name"):
        require_bounded_container_tree([], children=_leaf, max_depth=2, max_nodes=None, name=" ", kind="list")
    with pytest.raises(ValueError, match="kind"):
        require_bounded_container_tree([], children=_leaf, max_depth=2, max_nodes=None, name="payload", kind="\t")
    require_bounded_container_tree([], children=_leaf, max_depth=2, max_nodes=None, name="payload", kind="list")
