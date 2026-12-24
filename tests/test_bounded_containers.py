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


def test_tree_preflight_shared_dag_is_not_exponential() -> None:
    # 31 distinct lists, each referencing the previous one twice. Without a
    # node budget the preflight must not re-walk the shared subtree at every
    # reference: expanded, this is 2**30 leaves.
    node: list[object] = [0]
    for _ in range(30):
        node = [node, node]
    require_bounded_container_tree(
        node,
        children=_json_children,
        max_depth=64,
        max_nodes=None,
        name="tree",
        kind="pytree",
    )


def test_tree_preflight_shared_subtree_still_depth_checked_at_reuse() -> None:
    shared: list[object] = [[0]]
    # The shallow first reference memoizes nothing that may excuse the deep
    # second reference: shared sits at depth 6 there, its child at depth 7.
    root: list[object] = [shared, [[[[shared]]]]]
    with pytest.raises(ValueError, match="nesting depth"):
        require_bounded_container_tree(
            root,
            children=_json_children,
            max_depth=6,
            max_nodes=None,
            name="tree",
            kind="pytree",
        )


def test_tree_preflight_node_budget_counts_shared_references() -> None:
    shared: list[object] = [[1]]
    with pytest.raises(ValueError, match="resource limit"):
        require_bounded_container_tree(
            [shared, shared],
            children=_json_children,
            max_depth=4,
            max_nodes=5,
            name="payload",
            kind="JSON",
        )
