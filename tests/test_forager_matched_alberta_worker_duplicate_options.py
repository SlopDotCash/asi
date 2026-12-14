"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import _forager_matched_alberta_worker as worker

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        worker._parser().parse_args(
            [
                "--configuration", "c.json",
                "--seed", "1",
                "--seed", "2",
                "--horizon", "3",
                "--output-root", "out",
            ]
        )
    assert excinfo.value.code == 2


def test_single_scalar_options_still_parse() -> None:
    args = worker._parser().parse_args(
        [
            "--configuration", "c.json",
            "--seed", "1",
            "--horizon", "3",
            "--output-root", "out",
        ]
    )
    assert args.seed == 1
