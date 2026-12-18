"""Surrogate strings must fail with the provenance error type."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.historical_forager_provenance import (
    HistoricalForagerProvenanceError,
    historical_forager_provenance,
    validate_historical_forager_provenance,
)


def test_surrogate_value_raises_provenance_error() -> None:
    payload = historical_forager_provenance()
    payload["family_id"] = "\ud800"
    with pytest.raises(HistoricalForagerProvenanceError, match="valid UTF-8"):
        validate_historical_forager_provenance(payload)


def test_surrogate_key_raises_provenance_error() -> None:
    payload = historical_forager_provenance()
    payload["\ud800"] = "x"
    with pytest.raises(HistoricalForagerProvenanceError, match="valid UTF-8"):
        validate_historical_forager_provenance(payload)
