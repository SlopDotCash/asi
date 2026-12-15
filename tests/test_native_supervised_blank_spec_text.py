"""Native supervised suite blank spec text."""

from __future__ import annotations

import dataclasses

import pytest

from alberta_framework.benchmarks.native_supervised_suite import CATALOG


def test_a_blank_canonical_dataset_is_refused() -> None:
    with pytest.raises(ValueError, match="canonical_dataset"):
        dataclasses.replace(CATALOG[0], canonical_dataset=" ")
    with pytest.raises(ValueError, match="native_transform"):
        dataclasses.replace(CATALOG[0], native_transform="\t")
    assert CATALOG[0].canonical_dataset
