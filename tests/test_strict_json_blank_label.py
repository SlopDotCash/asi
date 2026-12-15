"""Strict JSON loader blank labels."""

from __future__ import annotations

import pytest

from alberta_framework._strict_json import load_strict_json_object_from_text


def test_a_blank_label_is_refused() -> None:
    for label in ("", " ", "\t"):
        with pytest.raises(ValueError, match="label"):
            load_strict_json_object_from_text("{}", label=label)
    assert load_strict_json_object_from_text("{}", label="payload") == {}
