"""Refuse abbreviated long options in the scale-robust feature CLI.

``--out``/``--ver`` must not be silently accepted as ``--output``/``--verify``
(argparse's default ``allow_abbrev=True``): a mistyped or truncated flag in a
script that generates/verifies a frozen evidence artifact should be a usage
error, not a silently different invocation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation import scale_robust_feature_cli

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [["--out", "new.json"], ["--ver", "evidence.json"], ["--o", "new.json"]],
)
def test_abbreviated_long_options_are_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        scale_robust_feature_cli.main(argv)
    assert excinfo.value.code == 2


def test_full_long_options_still_parse() -> None:
    args = scale_robust_feature_cli._parser().parse_args(
        ["--output", "new.json", "--verify", "evidence.json"]
    )
    assert args.output == Path("new.json")
    assert args.verify == Path("evidence.json")
