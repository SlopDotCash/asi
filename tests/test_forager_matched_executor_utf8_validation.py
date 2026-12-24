"""Executor UTF-8 validation must fail closed as ForagerMatchedExecutorError.

Lone-surrogate JSON text, ``\\ud800`` escapes, surrogate record strings,
and undecodable source-tree filenames previously leaked UnicodeEncodeError
(or were credited and crashed downstream UTF-8 sorts) instead of a clean
domain refusal. The protocol sibling already refuses all of these.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_matched_executor import (
    ForagerMatchedExecutorError,
    _decode_mapping,
    _integer,
    _object,
    _safe_relative,
    _string,
    canonical_json_bytes,
    decode_strict_json,
    source_inventory,
)

pytestmark = pytest.mark.unit

SURROGATE = "\ud800"


def test_decode_strict_json_rejects_str_with_lone_surrogate() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="not UTF-8"):
        decode_strict_json('{"a":"' + SURROGATE + '"}')


def test_decode_strict_json_rejects_surrogate_escape_value() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="valid Unicode"):
        decode_strict_json(b'{"a":"\\ud800"}')


def test_decode_strict_json_rejects_surrogate_escape_key() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="valid Unicode"):
        decode_strict_json(b'{"\\ud800":1}')


def test_decode_strict_json_rejects_nested_surrogate_escape() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="valid Unicode"):
        decode_strict_json(b'{"a":[{"b":"x\\udc00y"}]}')


def test_decode_mapping_rejects_str_with_lone_surrogate() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="not UTF-8"):
        _decode_mapping('{"a":"' + SURROGATE + '"}', "probe")


def test_string_rejects_lone_surrogate() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="valid Unicode"):
        _string("res" + SURROGATE, "result_root")


def test_safe_relative_rejects_surrogate_path() -> None:
    with pytest.raises(ForagerMatchedExecutorError, match="valid Unicode"):
        _safe_relative("a" + SURROGATE + "/b.py", "path")


def test_source_inventory_rejects_undecodable_filename(tmp_path: Path) -> None:
    descriptor = os.open(
        os.path.join(os.fsencode(tmp_path), b"bad\xff.py"), os.O_CREAT | os.O_WRONLY
    )
    try:
        os.write(descriptor, b"x = 1\n")
    finally:
        os.close(descriptor)
    (tmp_path / "ok.py").write_bytes(b"y = 2\n")
    with pytest.raises(ForagerMatchedExecutorError, match="not valid UTF-8"):
        source_inventory(tmp_path)


def test_genuine_json_still_decodes() -> None:
    assert decode_strict_json(b'{"a":1,"b":[1.5,"x"]}') == {"a": 1, "b": [1.5, "x"]}
    assert decode_strict_json('{"a":"caf\\u00e9"}') == {"a": "café"}


def test_genuine_strings_and_inventory_unchanged(tmp_path: Path) -> None:
    assert _string("results", "result_root") == "results"
    assert _safe_relative("a/b.py", "path") == "a/b.py"
    (tmp_path / "a.py").write_bytes(b"y = 2\n")
    inventory = source_inventory(tmp_path)
    assert inventory["files"][0]["path"] == "a.py"
    assert canonical_json_bytes({"b": [1, 2.5], "a": "x"}) == b'{"a":"x","b":[1,2.5]}'


def test_string_rejects_surrogate_label() -> None:
    with pytest.raises(
        ForagerMatchedExecutorError, match="field label must contain valid Unicode"
    ) as caught:
        _string("results", "result" + SURROGATE)
    str(caught.value).encode("utf-8")


def test_validation_helpers_reject_surrogate_labels() -> None:
    label = "field" + SURROGATE
    with pytest.raises(ForagerMatchedExecutorError, match="field label"):
        _object([], label)
    with pytest.raises(ForagerMatchedExecutorError, match="field label"):
        _integer("1", label, minimum=0, maximum=2)
    with pytest.raises(ForagerMatchedExecutorError, match="field label"):
        _decode_mapping(b"{}", label)
