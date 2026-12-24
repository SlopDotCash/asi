"""Surrogate family_id must fail closed as HistoricalForagerContractError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.historical_forager import (
    HistoricalForagerContractError,
    HistoricalForagerPairingIdentity,
)

pytestmark = pytest.mark.unit

_SHA = "a" * 64


def _identity(family_id: str) -> HistoricalForagerPairingIdentity:
    return HistoricalForagerPairingIdentity(
        family_id=family_id,
        provenance_sha256=_SHA,
        seed=0,
        aperture_size=1,
        steps=1,
        semantic_contract_sha256=_SHA,
        environment_adapter_mode="development_unverified_factory",
        runtime_sha256=_SHA,
    )


def test_rejects_surrogate_family_id() -> None:
    with pytest.raises(HistoricalForagerContractError, match="must be valid UTF-8"):
        _identity("family\ud800")


def test_ordinary_family_id_accepted() -> None:
    assert _identity("family").family_id == "family"
