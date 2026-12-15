"""Historical forager blank family_id."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.historical_forager import (
    HistoricalForagerPairingIdentity,
)


def _identity(family_id: str) -> HistoricalForagerPairingIdentity:
    return HistoricalForagerPairingIdentity(
        family_id=family_id,
        provenance_sha256="a" * 64,
        seed=1,
        aperture_size=1,
        steps=10,
        semantic_contract_sha256="b" * 64,
        environment_adapter_mode="development_unverified_factory",
        runtime_sha256="c" * 64,
    )


def test_a_blank_family_id_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="family_id"):
            _identity(value)
    assert _identity("forager").family_id == "forager"
