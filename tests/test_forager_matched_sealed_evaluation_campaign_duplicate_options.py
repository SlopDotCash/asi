"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import (
    forager_matched_sealed_evaluation_campaign as sealed,
)

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        sealed._cli(
            [
                "verify",
                "--seal-root", "a",
                "--seal-root", "b",
                "--qualification-root", "q",
                "--output-root", "o",
            ]
        )
    assert excinfo.value.code == 2


def test_duplicate_mutation_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        sealed._cli(
            [
                "prepare",
                "--qualification-root", "q",
                "--seal-root", "s",
                "--output-root", "o",
                "--trust-anchor", "a",
                "--trust-anchor", "b",
            ]
        )
    assert excinfo.value.code == 2
