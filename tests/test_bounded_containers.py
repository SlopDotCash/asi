"""Shared host-container preflight contracts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import pytest

from alberta_framework._bounded_containers import (
    require_bounded_container_tree,
    require_json_text_nesting,
)


def _json_children(value: object) -> Iterable[object] | None:
    if type(value) is list:
        return cast(list[object], value)
    if type(value) is dict:
        return cast(dict[str, object], value).values()
    return None


def test_tree_preflight_allows_shared_acyclic_subtrees() -> None:
    shared: list[object] = [[1]]
    require_bounded_container_tree(
        [shared, shared],
        children=_json_children,
        max_depth=4,
        max_nodes=8,
        name="payload",
        kind="JSON",
    )


def test_tree_preflight_rejects_cycle_depth_and_node_budget() -> None:
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="cyclic JSON"):
        require_bounded_container_tree(
            cyclic,
            children=_json_children,
            max_depth=4,
            max_nodes=8,
            name="payload",
            kind="JSON",
        )
    with pytest.raises(ValueError, match="nesting depth"):
        require_bounded_container_tree(
            [[[[0]]]],
            children=_json_children,
            max_depth=3,
            max_nodes=None,
            name="payload",
            kind="JSON",
        )
    with pytest.raises(ValueError, match="resource limit"):
        require_bounded_container_tree(
            [0, 1, 2],
            children=_json_children,
            max_depth=2,
            max_nodes=3,
            name="payload",
            kind="JSON",
        )


def test_json_text_scanner_ignores_brackets_inside_escaped_strings() -> None:
    text = '{"literal":"[\\\"]}","nested":[{}]}'
    assert require_json_text_nesting(text, max_depth=3, name="payload") == text
    with pytest.raises(ValueError, match="nesting limit"):
        require_json_text_nesting("[[[[]]]]", max_depth=3, name="payload")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_depth": 0, "max_nodes": None, "name": "x", "kind": "tree"}, "max_depth"),
        ({"max_depth": 1, "max_nodes": 0, "name": "x", "kind": "tree"}, "max_nodes"),
        ({"max_depth": 1, "max_nodes": None, "name": "", "kind": "tree"}, "name"),
        ({"max_depth": 1, "max_nodes": None, "name": "x", "kind": ""}, "kind"),
    ],
)
def test_tree_preflight_rejects_invalid_own_configuration(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        require_bounded_container_tree([], children=_json_children, **kwargs)  # type: ignore[arg-type]


def test_tree_preflight_shared_dag_is_not_rewalked_exponentially() -> None:
    # Each level shares the previous node twice: depth stays small while the
    # expanded tree has ~2**31 nodes.  The preflight must charge the shared
    # subtree from memory instead of re-walking every occurrence.
    node: list[object] = [0]
    for _ in range(30):
        node = [node, node]
    require_bounded_container_tree(
        node,
        children=_json_children,
        max_depth=64,
        max_nodes=None,
        name="payload",
        kind="JSON",
    )


def test_tree_preflight_shared_subtree_still_charges_expanded_nodes() -> None:
    shared: list[object] = [[1]]
    # Expanded count is root + 3 + 3 = 7 even though shared is walked once.
    require_bounded_container_tree(
        [shared, shared],
        children=_json_children,
        max_depth=4,
        max_nodes=7,
        name="payload",
        kind="JSON",
    )
    with pytest.raises(ValueError, match="resource limit"):
        require_bounded_container_tree(
            [shared, shared],
            children=_json_children,
            max_depth=4,
            max_nodes=6,
            name="payload",
            kind="JSON",
        )


def test_tree_preflight_shared_subtree_reused_deeper_still_checks_depth() -> None:
    shared: list[object] = [[0]]
    # First occurrence bottoms out at depth 3; the second, nested two levels
    # deeper, would bottom out at depth 5.
    with pytest.raises(ValueError, match="nesting depth"):
        require_bounded_container_tree(
            [shared, [[shared]]],
            children=_json_children,
            max_depth=4,
            max_nodes=None,
            name="payload",
            kind="JSON",
        )
