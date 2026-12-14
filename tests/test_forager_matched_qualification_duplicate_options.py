"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import forager_matched_qualification as qualification

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        qualification._cli(
            ["verify", "--output-root", "a", "--output-root", "b"]
        )
    assert excinfo.value.code == 2


def test_duplicate_probe_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        qualification._container_probe(["--seed", "0", "--seed", "1"])
    assert excinfo.value.code == 2
