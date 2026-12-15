"""TeLAPA catalog blank protocol text."""

from __future__ import annotations

import dataclasses

import pytest

from alberta_framework.benchmarks.telapa_qualification import TeLAPACatalogEntry


def test_a_blank_protocol_difference_is_refused() -> None:
    entry = TeLAPACatalogEntry()
    blank = (" ",) + entry.protocol_differences[1:]
    with pytest.raises(ValueError, match="protocol differences"):
        dataclasses.replace(entry, protocol_differences=blank).validate()
    with pytest.raises(ValueError, match="protocol differences"):
        dataclasses.replace(entry, paper_mechanism=" ").validate()
    entry.validate()
