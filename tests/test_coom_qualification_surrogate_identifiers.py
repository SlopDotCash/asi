"""coom_qualification surrogate strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.coom_qualification import COOMCatalogEntry

pytestmark = pytest.mark.unit


def test_rejects_surrogate_benchmark_id() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        COOMCatalogEntry(benchmark_id="bad\ud800")


def test_rejects_surrogate_license_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        COOMCatalogEntry(license="bad\udfff")


def test_ordinary_catalog_entry_accepted() -> None:
    assert COOMCatalogEntry().benchmark_id == "coom"
