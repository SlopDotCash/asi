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


def test_json_text_scanner_refuses_unmatched_closing_brackets() -> None:
    # A leading run of unmatched closers drove the depth counter negative,
    # so the value after it could nest that many levels past max_depth
    # before the limit tripped: this text nests five deep and passed a
    # max_depth=3 preflight, handing the recursive JSON parser exactly the
    # depth the scanner exists to refuse.
    with pytest.raises(ValueError, match="unmatched closing bracket"):
        require_json_text_nesting(
            "]]][[[[[0]]]]]", max_depth=3, name="payload"
        )
    with pytest.raises(ValueError, match="unmatched closing bracket"):
        require_json_text_nesting("}", max_depth=3, name="payload")
    # Balanced text at the limit still passes, brackets in strings aside.
    assert (
        require_json_text_nesting("[[[0]]]", max_depth=3, name="payload")
        == "[[[0]]]"
    )
