"""Regression tests for counted-byte file identities."""

from __future__ import annotations

import hashlib

import pytest

from alberta_framework.benchmarks import ipmnist_provenance as provenance


def test_file_identity_reports_the_bytes_actually_hashed(tmp_path):
    target = tmp_path / "input.bin"
    target.write_bytes(b"abc123")
    identity = provenance.file_identity(target)
    assert identity["bytes"] == 6
    assert identity["sha256"] == hashlib.sha256(b"abc123").hexdigest()


def test_file_identity_refuses_a_size_that_disagrees_with_the_hash(tmp_path, monkeypatch):
    target = tmp_path / "input.bin"
    target.write_bytes(b"abc123")
    monkeypatch.setattr(
        provenance,
        "_sha256_file_counted",
        lambda path: (hashlib.sha256(b"abc123").hexdigest(), 7),
    )
    with pytest.raises(ValueError, match="changed while hashing"):
        provenance.file_identity(target)
