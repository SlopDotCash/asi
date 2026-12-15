"""JSON nesting preflight blank labels."""

from __future__ import annotations

import pytest

from alberta_framework._bounded_containers import require_json_text_nesting


def test_a_blank_name_is_refused() -> None:
    for name in ("", " ", "\t"):
        with pytest.raises(ValueError, match="name"):
            require_json_text_nesting("{}", max_depth=2, name=name)
    assert require_json_text_nesting("{}", max_depth=2, name="payload") == "{}"
