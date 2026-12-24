"""Unmatched closers must not offset later JSON nesting depth."""

from __future__ import annotations

import pytest

from alberta_framework._bounded_containers import require_json_text_nesting


def test_unmatched_closers_do_not_create_nesting_credit() -> None:
    with pytest.raises(ValueError, match="nesting limit"):
        require_json_text_nesting("]] [[[]]]", max_depth=2, name="payload")
    assert require_json_text_nesting("]] [[]]", max_depth=2, name="payload") == "]] [[]]"
