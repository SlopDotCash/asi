"""Abbreviated long options must not launch a Forager benchmark run."""

from __future__ import annotations

import pytest

from alberta_framework import forager_cli

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [["--step", "5"], ["--out", "x"], ["--pres", "relearning"], ["--gamm", "0.9"]],
)
def test_abbreviated_options_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        forager_cli._parser().parse_args(argv)
    assert excinfo.value.code == 2


def test_exact_options_still_parse() -> None:
    args = forager_cli._parser().parse_args(["--steps", "5", "--preset", "relearning"])
    assert args.steps == 5
    assert args.preset == "relearning"
