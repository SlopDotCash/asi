"""Aggregate scalar bytes must trip the registry byte limit before json.dumps."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import development_provenance as provenance

pytestmark = pytest.mark.unit


def test_registry_rejects_aggregate_string_bytes_before_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_dumps(*args: object, **kwargs: object) -> str:
        raise AssertionError("json.dumps must not run for an oversized registry")

    monkeypatch.setattr(provenance.json, "dumps", forbidden_dumps)
    # Each string is within the per-string limit, but their aggregate UTF-8
    # length already exceeds the canonical byte limit; the escaped dumps
    # form would be several times larger still.
    payload = ["\x01" * provenance._MAX_REGISTRY_STRING_BYTES] * 300
    with pytest.raises(ValueError, match="canonical JSON byte limit"):
        provenance.registry_sha256(payload)


def test_registry_rejects_aggregate_integer_digits_before_dump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_dumps(*args: object, **kwargs: object) -> str:
        raise AssertionError("json.dumps must not run for an oversized registry")

    monkeypatch.setattr(provenance.json, "dumps", forbidden_dumps)
    payload = [(1 << 13_000) + index for index in range(300)]
    with pytest.raises(ValueError, match="canonical JSON byte limit"):
        provenance.registry_sha256(payload)


def test_registry_still_accepts_bounded_scalars() -> None:
    assert provenance.registry_sha256({"seeds": (1, 2), "name": "lane"}) == (
        provenance.registry_sha256({"name": "lane", "seeds": [1, 2]})
    )
