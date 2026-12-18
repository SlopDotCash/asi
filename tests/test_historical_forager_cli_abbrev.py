"""Abbreviated long options in the historical forager CLI lane.

The main forager parser is covered separately; the historical parser
and its provenance/validate/pair subparsers still accepted --hel as
--help through argparse prefix matching.
"""

from __future__ import annotations

import pytest

from alberta_framework import forager_cli

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [
        ["--hel"],
        ["--he"],
        ["provenance", "--hel"],
        ["validate", "--hel"],
        ["pair", "--hel"],
    ],
)
def test_abbreviated_help_is_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        forager_cli._historical_parser().parse_args(argv)
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "argv", [["--help"], ["provenance", "--help"], ["validate", "--help"]]
)
def test_exact_help_still_works(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        forager_cli._historical_parser().parse_args(argv)
    assert excinfo.value.code == 0


def test_exact_subcommand_still_parses() -> None:
    args = forager_cli._historical_parser().parse_args(["provenance"])
    assert args.historical_command == "provenance"
