"""Hostile children-callback identities for the bounded-container preflight."""

from __future__ import annotations

import pytest

from alberta_framework._bounded_containers import require_bounded_container_tree

KWARGS = {"max_depth": 4, "max_nodes": 16, "name": "payload", "kind": "JSON"}


@pytest.mark.parametrize("hostile_children", [None, 5, "children", {}, []])
def test_preflight_rejects_non_callable_children(hostile_children) -> None:
    with pytest.raises(ValueError, match=r"children must be callable"):
        require_bounded_container_tree([1], children=hostile_children, **KWARGS)


@pytest.mark.parametrize(
    "hostile_return",
    [5, "ab", b"ab", {"a": 1}, {1, 2}, (item for item in [1, 2]), True],
)
def test_preflight_rejects_hostile_children_return(hostile_return) -> None:
    with pytest.raises(ValueError, match=r"children must return"):
        require_bounded_container_tree(
            [1], children=lambda node: hostile_return, **KWARGS
        )


def test_preflight_rejects_hostile_nested_children_return() -> None:
    def children(node):
        if type(node) is list:
            return node
        return "leaf-as-string"

    with pytest.raises(ValueError, match=r"children must return"):
        require_bounded_container_tree([[1]], children=children, **KWARGS)


def test_preflight_valid_children_still_run() -> None:
    def children(node):
        if type(node) is list:
            return node
        if type(node) is dict:
            return node.values()
        return None

    require_bounded_container_tree([{"a": [1, 2]}], children=children, **KWARGS)
    require_bounded_container_tree((1, (2,)), children=lambda n: n if type(n) is tuple else None,
                                   **KWARGS)
