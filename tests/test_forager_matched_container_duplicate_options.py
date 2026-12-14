"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import _forager_matched_container as container

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        container._parser().parse_args(
            ["--contract", "a.json", "--contract", "b.json", "run"]
        )
    assert excinfo.value.code == 2


def test_duplicate_subcommand_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        container._parser().parse_args(
            [
                "--contract", "a.json", "run",
                "--python", "p",
                "--source-root", "s",
                "--entrypoint", "e",
                "--python-import-root", "i",
                "--config", "c",
                "--source-inventory-sha256", "x",
                "--configuration-sha256", "y",
                "--invocation-style", "z",
                "--result-root", "r",
                "--seed", "1",
                "--seed", "2",
                "--horizon", "3",
            ]
        )
    assert excinfo.value.code == 2
