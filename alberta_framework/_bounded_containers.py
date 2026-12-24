"""Iterative bounds for host containers before recursive library calls.

Python, JAX, NumPy, and JSON entry points do not share one failure mode for
deep or cyclic host values: depending on the implementation they can raise
``RecursionError``/``SystemError`` or spend unbounded work before a protocol's
own validator runs.  This module supplies the structural preflight only.  Each
consumer keeps its domain-specific type, shape, numeric, and resource checks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

ContainerChildren = Callable[[object], Iterable[object] | None]


def require_bounded_container_tree(
    root: object,
    *,
    children: ContainerChildren,
    max_depth: int,
    max_nodes: int | None,
    name: str,
    kind: str,
) -> None:
    """Reject excessive depth, cycles, and optionally excessive node count.

    The walk is iterative and tracks only the active ancestry path, so shared
    acyclic subtrees remain valid while true cycles fail before a recursive
    downstream consumer sees them.  ``children`` must return ``None`` for a
    leaf and an iterable for a container.

    A completed shared subtree is walked only once: its container height and
    expanded node count are remembered and charged again at each later
    occurrence.  Re-walking every occurrence would make this preflight itself
    exponential on a shared-subtree DAG (``node = [node, node]`` repeated)
    even though the depth is small and no node budget is set, which is
    exactly the unbounded work the preflight exists to prevent.
    """

    if type(max_depth) is not int or max_depth < 1:
        raise ValueError("max_depth must be a positive exact integer")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 1):
        raise ValueError("max_nodes must be a positive exact integer or None")
    if type(name) is not str or not name:
        raise ValueError("name must be a non-empty exact string")
    if type(kind) is not str or not kind:
        raise ValueError("kind must be a non-empty exact string")

    root_children = children(root)
    if root_children is None:
        return
    nodes_seen = 1
    ancestors = {id(root)}
    # Completed subtrees by identity: (node, expanded node count, container
    # height).  The node reference is retained so its id cannot be reused by
    # a different object while the entry lives.
    completed: dict[int, tuple[object, int, int]] = {}
    # Parallel frame stacks; subtree counts/heights accumulate as children
    # of the top frame finish.
    frame_nodes: list[object] = [root]
    frame_iterators: list[Iterator[object]] = [iter(root_children)]
    frame_depths: list[int] = [1]
    frame_subtree_nodes: list[int] = [1]
    frame_subtree_heights: list[int] = [1]
    while frame_nodes:
        node = frame_nodes[-1]
        depth = frame_depths[-1]
        if depth > max_depth:
            raise ValueError(f"{name} exceeds the maximum {kind} nesting depth")
        try:
            child = next(frame_iterators[-1])
        except StopIteration:
            frame_nodes.pop()
            frame_iterators.pop()
            frame_depths.pop()
            subtree_nodes = frame_subtree_nodes.pop()
            subtree_height = frame_subtree_heights.pop()
            ancestors.discard(id(node))
            completed[id(node)] = (node, subtree_nodes, subtree_height)
            if frame_nodes:
                frame_subtree_nodes[-1] += subtree_nodes
                frame_subtree_heights[-1] = max(
                    frame_subtree_heights[-1], subtree_height + 1
                )
            continue

        child_children = children(child)
        if child_children is None:
            nodes_seen += 1
            if max_nodes is not None and nodes_seen > max_nodes:
                raise ValueError(f"{name} exceeds the {kind} value resource limit")
            frame_subtree_nodes[-1] += 1
            continue
        nodes_seen += 1
        if max_nodes is not None and nodes_seen > max_nodes:
            raise ValueError(f"{name} exceeds the {kind} value resource limit")
        child_id = id(child)
        if child_id in ancestors:
            raise ValueError(f"{name} contains a cyclic {kind}")
        child_depth = depth + 1
        if child_depth > max_depth:
            raise ValueError(f"{name} exceeds the maximum {kind} nesting depth")
        memo = completed.get(child_id)
        if memo is not None:
            _, memo_nodes, memo_height = memo
            if child_depth + memo_height - 1 > max_depth:
                raise ValueError(
                    f"{name} exceeds the maximum {kind} nesting depth"
                )
            # The occurrence itself was counted above; charge the rest of
            # its expanded subtree without walking it again.
            nodes_seen += memo_nodes - 1
            if max_nodes is not None and nodes_seen > max_nodes:
                raise ValueError(f"{name} exceeds the {kind} value resource limit")
            frame_subtree_nodes[-1] += memo_nodes
            frame_subtree_heights[-1] = max(
                frame_subtree_heights[-1], memo_height + 1
            )
            continue
        ancestors.add(child_id)
        frame_nodes.append(child)
        frame_iterators.append(iter(child_children))
        frame_depths.append(child_depth)
        frame_subtree_nodes.append(1)
        frame_subtree_heights.append(1)


def require_json_text_nesting(
    text: object,
    *,
    max_depth: int,
    name: str,
) -> str:
    """Preflight JSON bracket depth without counting brackets inside strings."""

    if type(text) is not str:
        raise ValueError(f"{name} must be canonical JSON")
    if type(max_depth) is not int or max_depth < 1:
        raise ValueError("max_depth must be a positive exact integer")
    if type(name) is not str or not name:
        raise ValueError("name must be a non-empty exact string")

    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"{name} exceeds the JSON nesting limit")
        elif character in "]}":
            depth -= 1
    return text
