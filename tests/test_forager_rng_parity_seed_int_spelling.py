"""Regression: rng parity --seed reads plain decimal only, like --actions."""
import pytest
from alberta_framework.benchmarks.forager_rng_parity import build_argument_parser
@pytest.mark.parametrize("seed", ["+1", "0_1", " 1", "١"])
def test_non_plain_seed_spellings_refused(seed):
    with pytest.raises(SystemExit) as exc:
        build_argument_parser().parse_args(["--seed", seed, "--actions", "0"])
    assert exc.value.code == 2
def test_plain_seed_spelling_still_parses():
    args = build_argument_parser().parse_args(["--seed", "1", "--actions", "0"])
    assert args.seed == 1
    assert args.actions == (0,)
