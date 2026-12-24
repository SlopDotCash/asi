"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from alberta_framework.benchmarks import forager_matrix as lane

    with pytest.raises(SystemExit) as excinfo:
        lane._parser().parse_args(
            ["manifest.json", "--output-dir", "a", "--output-dir", "b"]
        )
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_single_scalar_options_still_parse() -> None:
    from alberta_framework.benchmarks import forager_matrix as lane

    args = lane._parser().parse_args(["manifest.json", "--output-dir", "a"])
    assert str(args.output_dir) == "a"
