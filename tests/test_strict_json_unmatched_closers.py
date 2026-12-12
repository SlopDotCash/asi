"""Unmatched closers must not offset later JSON nesting depth."""

from __future__ import annotations

import pytest

from alberta_framework._strict_json import load_strict_json_object_from_text


def test_unmatched_closers_do_not_offset_nesting_depth() -> None:
    deep = '{"a":' + "[" * 64 + "]" * 64 + "}"
    with pytest.raises(ValueError, match="nesting-depth limit"):
        load_strict_json_object_from_text("]]" + deep, label="payload")


def test_balanced_payload_within_depth_limit_still_loads() -> None:
    payload = '{"a":' + "[" * 62 + "1" + "]" * 62 + "}"
    expected: object = 1
    for _ in range(62):
        expected = [expected]
    assert load_strict_json_object_from_text(payload, label="payload") == {
        "a": expected
    }
