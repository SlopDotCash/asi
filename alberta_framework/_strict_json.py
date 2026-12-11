"""Shared strict JSON loading and comparison for integrity-sensitive artifacts."""

from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path
from typing import Any, NoReturn, cast

_CONCRETE_PATH_TYPE = type(Path())
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_JSON_DEPTH = 64
_MAX_JSON_VALUES = 1_000_000


def _require_path(value: object, *, name: str = "path") -> Path:
    if type(value) is str:
        return Path(value)
    if type(value) is _CONCRETE_PATH_TYPE:
        return Path(value)
    raise ValueError(f"{name} must be an exact str or Path")


def _reject_nonstandard_constant(value: str) -> NoReturn:
    if type(value) is not str:
        raise ValueError("non-standard JSON numeric constant must be an exact string")
    raise ValueError("non-standard JSON numeric constant is forbidden")


def _parse_finite_float(value: str) -> float:
    if type(value) is not str:
        raise ValueError("JSON float token must be an exact string")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number is forbidden")
    if parsed == 0.0:
        # Overflow fails closed above; underflow must too. A nonzero token
        # such as 1e-400 otherwise loads as exactly 0.0, silently rewriting
        # a configured value into a different identity. Only the mantissa
        # decides whether the token is a true zero (0.00e-400 stays legal).
        mantissa = value.lower().split("e", 1)[0]
        if any(character in "123456789" for character in mantissa):
            raise ValueError("JSON number underflows to zero and is forbidden")
    return parsed


def _reject_duplicate_object_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    if type(pairs) is not list:
        raise ValueError("JSON object pairs must be an exact list")
    parsed: dict[str, Any] = {}
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("JSON object entries must be exact key-value pairs")
        key, value = pair
        if type(key) is not str:
            raise ValueError("JSON object keys must be exact strings")
        if key in parsed:
            raise ValueError("duplicate JSON object key")
        parsed[key] = value
    return parsed


def _scan_json_nesting(text: str) -> None:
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
            if depth > _MAX_JSON_DEPTH:
                raise ValueError("JSON payload exceeds the nesting-depth limit")
        elif character in "]}":
            depth -= 1


def _decode_bounded_utf8_json(path: Path) -> str:
    descriptor: int | None = None
    try:
        initial_metadata = os.lstat(path)
        if not stat.S_ISREG(initial_metadata.st_mode):
            raise ValueError("strict JSON input must be a regular file, not a symlink")
        flags = os.O_RDONLY
        flags |= getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(path, flags)
        opened_metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened_metadata.st_mode)
            or opened_metadata.st_dev != initial_metadata.st_dev
            or opened_metadata.st_ino != initial_metadata.st_ino
        ):
            raise ValueError("strict JSON input must be one stable regular file")
        if opened_metadata.st_size > _MAX_JSON_BYTES:
            raise ValueError("JSON payload exceeds the byte limit")
        chunks: list[bytes] = []
        remaining = _MAX_JSON_BYTES + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        final_metadata = os.fstat(descriptor)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if len(raw) != opened_metadata.st_size or any(
            getattr(opened_metadata, field) != getattr(final_metadata, field)
            for field in stable_fields
        ):
            raise ValueError("strict JSON input changed while being read")
    except OSError:
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("JSON payload exceeds the byte limit")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ValueError("JSON payload must be valid UTF-8") from error
    _scan_json_nesting(text)
    return text


def _loads_strict_json_object(text: str, *, label: str) -> dict[str, Any]:
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonstandard_constant,
            parse_float=_parse_finite_float,
            object_pairs_hook=_reject_duplicate_object_keys,
        )
    except RecursionError as error:
        raise ValueError("JSON payload exceeds the parser recursion limit") from error
    _validate_exact_json_tree(parsed)
    if type(parsed) is not dict:
        raise ValueError(f"{label}: payload must contain one JSON object")
    return parsed


def _require_valid_unicode(value: str) -> None:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("JSON strings must be valid Unicode") from error


def _validate_exact_json_tree(root: object) -> None:
    stack: list[tuple[object, int]] = [(root, 1)]
    values_seen = 0
    while stack:
        value, depth = stack.pop()
        values_seen += 1
        if values_seen > _MAX_JSON_VALUES:
            raise ValueError("JSON payload exceeds the value-count limit")
        if depth > _MAX_JSON_DEPTH:
            raise ValueError("JSON payload exceeds the nesting-depth limit")
        if type(value) is dict:
            for key, child in value.items():
                if type(key) is not str:
                    raise ValueError("JSON object keys must be exact strings")
                _require_valid_unicode(key)
                stack.append((child, depth + 1))
        elif type(value) is list:
            stack.extend((child, depth + 1) for child in value)
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError("non-finite JSON number is forbidden")
        elif type(value) is str:
            _require_valid_unicode(value)
        elif type(value) not in (int, bool, type(None)):
            raise ValueError("JSON payload contains a non-JSON value")


def _exact_json_equal(left: object, right: object) -> bool:
    """Compare JSON trees without Python's bool/int or int/float aliases."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        right_dict = cast(dict[str, object], right)
        return left.keys() == right_dict.keys() and all(
            _exact_json_equal(value, right_dict[key]) for key, value in left.items()
        )
    if type(left) is list:
        right_list = cast(list[object], right)
        return len(left) == len(right_list) and all(
            _exact_json_equal(item, other)
            for item, other in zip(left, right_list, strict=True)
        )
    return left == right


def load_strict_json_object(path: Path | str) -> dict[str, Any]:
    """Load one finite UTF-8 JSON object, rejecting duplicate keys at every depth."""

    resolved = _require_path(path, name="path")
    return _loads_strict_json_object(
        _decode_bounded_utf8_json(resolved),
        label=str(resolved),
    )


def load_strict_json_object_from_text(text: object, *, label: str) -> dict[str, Any]:
    """Parse one in-memory JSON object under the same bounds as the file loader."""

    if type(label) is not str or not label:
        raise ValueError("label must be a non-empty exact string")
    if type(text) is not str:
        raise ValueError(f"{label} must be an exact string")
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_JSON_BYTES:
        raise ValueError("JSON payload exceeds the byte limit")
    _scan_json_nesting(text)
    return _loads_strict_json_object(text, label=label)
