"""Abbreviated long options must not be accepted as spelled modes.

argparse accepts unambiguous prefixes by default, so ``--out path``
generated an artifact and ``--ver path`` verified one even though the
caller never spelled --output or --verify; a truncated flag in a
scripted invocation silently selected a mode instead of failing as a
usage error.
"""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.recurring_feature_cli import _parser

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    (["--out", "evidence.json"], ["--ver", "evidence.json"], ["--o", "x.json"]),
)
def test_abbreviated_options_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args(argv)
    assert excinfo.value.code == 2


def test_spelled_options_still_parse() -> None:
    args = _parser().parse_args(["--output", "evidence.json"])
    assert str(args.output) == "evidence.json"
    args = _parser().parse_args(["--verify", "evidence.json"])
    assert str(args.verify) == "evidence.json"
