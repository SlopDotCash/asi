"""Duplicate/abbreviated path options in the continual-IA CLI are refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation import continual_ia_cli

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [
        ["--out", "a.json"],
        ["--ver", "a.json"],
        ["--output", "a.json", "--output", "b.json"],
        ["--verify", "a.json", "--verify", "b.json"],
    ],
)
def test_duplicate_or_abbreviated_options_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        continual_ia_cli._parser().parse_args(argv)
    assert excinfo.value.code == 2


def test_single_options_still_parse() -> None:
    assert continual_ia_cli._parser().parse_args(
        ["--output", "a.json"]
    ).output == Path("a.json")
    assert continual_ia_cli._parser().parse_args(
        ["--verify", "a.json"]
    ).verify == Path("a.json")
    bare = continual_ia_cli._parser().parse_args([])
    assert bare.output is None
    assert bare.verify is None
