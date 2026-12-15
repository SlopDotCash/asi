"""NaP catalog blank text."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.nap_ipmnist import NaPCatalogEntry


def test_a_blank_status_is_refused() -> None:
    with pytest.raises(ValueError, match="official_nap_code_status"):
        NaPCatalogEntry(official_nap_code_status=" ").validate()
    entry = NaPCatalogEntry()
    blank = (" ",) + entry.protocol_differences[1:]
    with pytest.raises(ValueError, match="protocol differences"):
        NaPCatalogEntry(protocol_differences=blank).validate()
    entry.validate()
