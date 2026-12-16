"""Regression tests: --seed reads plain decimal digits only.

--actions already refuses non-ASCII / non-decimal parts; --seed used
type=int, so underscore, plus-sign, padded, and non-ASCII digit
spellings silently named a different-looking seed.
"""

import pytest

from alberta_framework.benchmarks import forager_rng_parity as lane


@pytest.mark.parametrize("spelling", ["1_0", "+5", " 5", "٥"])
def test_non_plain_seed_spellings_are_refused(spelling: str) -> None:
    parser = lane.build_argument_parser()
    with pytest.raises(SystemExit) as caught:
        parser.parse_args(["--seed", spelling, "--actions", "0"])
    assert caught.value.code == 2


def test_plain_seed_still_parses() -> None:
    args = lane.build_argument_parser().parse_args(
        ["--seed", "5", "--actions", "0,1"])
    assert args.seed == 5
    assert args.actions == (0, 1)
    assert lane._plain_int("-1") == -1
