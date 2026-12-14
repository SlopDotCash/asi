"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import forager_matched_campaign as campaign

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        campaign._cli(
            [
                "verify",
                "--qualification-root", "a",
                "--qualification-root", "b",
                "--output-root", "o",
            ]
        )
    assert excinfo.value.code == 2
