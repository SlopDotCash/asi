"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import forager_rng_parity as lane

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        lane.build_argument_parser().parse_args(
            ["--seed", "1", "--seed", "2", "--actions", "0,1"]
        )
    assert excinfo.value.code == 2


def test_single_scalar_options_still_parse() -> None:
    args = lane.build_argument_parser().parse_args(
        ["--seed", "1", "--actions", "0,1", "--collector", "direct"]
    )
    assert args.seed == 1
    assert args.collector == "direct"
