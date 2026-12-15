"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from alberta_framework.benchmarks import ipmnist_ceiling as lane

    with pytest.raises(SystemExit) as excinfo:
        lane._parser().parse_args(['stationary', '--seed', '1', '--seed', '2'])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_single_scalar_options_still_parse() -> None:
    from alberta_framework.benchmarks import ipmnist_ceiling as lane

    args = lane._parser().parse_args(['stationary', '--output-dir', 'out', '--seed', '1'])
    assert args.seed == 1
