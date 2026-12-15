"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import reference_life_scorecard as lane

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        lane._parser().parse_args(
            ["plan", "--output", "a.json", "--output", "b.json"]
        )
    assert excinfo.value.code == 2


def test_single_scalar_options_still_parse() -> None:
    args = lane._parser().parse_args(["plan", "--output", "a.json"])
    assert args.command == "plan"
    assert str(args.output) == "a.json"
