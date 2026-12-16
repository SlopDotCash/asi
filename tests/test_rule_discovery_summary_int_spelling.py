"""Rule-discovery summary --seeds reads plain decimal digits only."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.rule_discovery_summary import _parser

pytestmark = pytest.mark.unit

_BASE = ["--screen-dir", "screen", "--confirm-dir", "confirm"]


@pytest.mark.parametrize("bad", ["1_0", "+5", " 5", "٥"])
def test_seeds_refuses_non_plain_spelling(bad: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args([*_BASE, "--seeds", bad])
    assert excinfo.value.code == 2


def test_plain_spellings_still_parse() -> None:
    args = _parser().parse_args([*_BASE, "--seeds", "-1", "0", "2"])
    assert args.seeds == [-1, 0, 2]
