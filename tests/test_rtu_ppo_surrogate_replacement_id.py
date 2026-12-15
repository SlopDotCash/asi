"""Surrogate replacement_id must fail closed as RTUPPORngIsolationError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_rtu_ppo_rng_isolation import (
    RTUPPORngIsolationError,
    SourceReplacement,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_replacement_id() -> None:
    with pytest.raises(RTUPPORngIsolationError, match="must be valid UTF-8"):
        SourceReplacement("rep\ud800", b"a", b"b")


def test_ordinary_replacement_id_accepted() -> None:
    assert SourceReplacement("rep", b"a", b"b").replacement_id == "rep"
