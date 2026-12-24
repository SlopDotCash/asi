"""nap_ipmnist surrogate catalog text must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.nap_ipmnist import NaPCatalogEntry

pytestmark = pytest.mark.unit


def test_rejects_surrogate_status() -> None:
    entry = NaPCatalogEntry(official_nap_code_status="bad\ud800")
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        entry.validate()


def test_rejects_surrogate_repository() -> None:
    entry = NaPCatalogEntry(disclosed_baseline_repository="bad\udfff")
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        entry.validate()


def test_ordinary_accepted() -> None:
    NaPCatalogEntry().validate()
