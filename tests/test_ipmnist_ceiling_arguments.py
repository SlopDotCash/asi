"""Refuse abbreviated long options in the IPMNIST ceiling CLI.

``--out``/``--see``/``--ep`` must not be silently accepted as
``--output-dir``/``--seed``/``--epochs`` (argparse's default
``allow_abbrev=True``): a truncated flag in a ceiling-run producer
should be a usage error, not a silently different invocation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks import ipmnist_ceiling

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [
        ["full", "--out", "x", "--seed", "1"],
        ["full", "--output-dir", "x", "--see", "1"],
        ["full", "--output-dir", "x", "--seed", "1", "--ep", "2"],
        ["full", "--output-dir", "x", "--seed", "1", "--ba", "64"],
    ],
)
def test_abbreviated_long_options_are_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        ipmnist_ceiling.main(argv)
    assert excinfo.value.code == 2


def test_full_long_options_still_parse() -> None:
    args = ipmnist_ceiling._parser().parse_args(
        ["full", "--output-dir", "x", "--seed", "1", "--epochs", "2"]
    )
    assert args.output_dir == Path("x")
    assert args.seed == 1
    assert args.epochs == 2
