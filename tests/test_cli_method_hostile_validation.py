"""Hostile argv containers for the Step 1/2 smoke entry points."""

from __future__ import annotations

import pytest

from alberta_framework import cli


@pytest.mark.parametrize("entrypoint", [cli.step1_smoke_main, cli.step2_smoke_main])
@pytest.mark.parametrize(
    "argv",
    [
        "--steps 1",
        b"--steps",
        {"--steps": "1"},
        [1, 2],
        [("--steps",)],
        5,
    ],
)
def test_smoke_argv_requires_exact_str_sequence(
    entrypoint: object,
    argv: object,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        entrypoint(argv)  # type: ignore[operator]
    assert excinfo.value.code == 2
    assert "argv must be" in capsys.readouterr().err


def test_require_argv_accepts_none_list_and_tuple() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    assert cli._require_argv(parser, None) is None
    assert cli._require_argv(parser, ["--steps", "1"]) == ["--steps", "1"]
    assert cli._require_argv(parser, ("--steps", "1")) == ["--steps", "1"]
