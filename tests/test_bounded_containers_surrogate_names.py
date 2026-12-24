"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework._bounded_containers import (
    require_bounded_container_tree,
    require_json_text_nesting,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_name_and_kind() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        require_bounded_container_tree(
            [], children=lambda _: None, max_depth=1, max_nodes=None,
            name="tree\ud800", kind="list",
        )
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        require_bounded_container_tree(
            [], children=lambda _: None, max_depth=1, max_nodes=None,
            name="tree", kind="list\ud800",
        )


def test_rejects_surrogate_json_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        require_json_text_nesting("{}", max_depth=2, name="doc\ud800")


def test_ordinary_still_accepted() -> None:
    assert require_json_text_nesting("{}", max_depth=2, name="doc") == "{}"
