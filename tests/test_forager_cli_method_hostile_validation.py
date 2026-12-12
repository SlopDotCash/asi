"""Hostile argv containers for the Forager CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework import forager_cli


@pytest.mark.parametrize(
    "argv",
    [
        "--help",
        b"--help",
        {"--help": 1},
        [1],
        5,
    ],
)
def test_main_argv_requires_exact_str_sequence(
    argv: object,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        forager_cli.main(argv)  # type: ignore[arg-type]
    assert excinfo.value.code == 2
    assert "argv must be" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        "provenance",
        b"provenance",
        {"provenance": 1},
        [1],
        5,
    ],
)
def test_historical_argv_requires_exact_str_sequence(
    argv: object,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        forager_cli.historical_main(argv)  # type: ignore[arg-type]
    assert excinfo.value.code == 2
    assert "argv must be" in capsys.readouterr().err


def test_historical_prog_requires_exact_str(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        forager_cli.historical_main(["provenance"], prog=5)  # type: ignore[arg-type]
    assert excinfo.value.code == 2
    assert "prog must be" in capsys.readouterr().err


def test_require_argv_accepts_none_list_and_tuple() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    assert forager_cli._require_argv(parser, None) is None
    assert forager_cli._require_argv(parser, ["--help"]) == ["--help"]
    assert forager_cli._require_argv(parser, ("--help",)) == ["--help"]
