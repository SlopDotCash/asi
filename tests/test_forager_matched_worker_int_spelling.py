"""Regression: worker --seed/--horizon read plain decimal digits only."""
import pytest
from alberta_framework.benchmarks import _forager_matched_alberta_worker as worker
def _args(seed, horizon):
    return ["--configuration", "c.json", "--seed", seed,
            "--horizon", horizon, "--output-root", "out"]
@pytest.mark.parametrize("flag", ["seed", "horizon"])
@pytest.mark.parametrize("spelling", ["+4", "1_0", " 4", "٤"])
def test_non_plain_spellings_refused(flag, spelling):
    seed = spelling if flag == "seed" else "1"
    horizon = spelling if flag == "horizon" else "4"
    with pytest.raises(SystemExit) as exc:
        worker._parser().parse_args(_args(seed, horizon))
    assert exc.value.code == 2
def test_plain_spelling_still_parses():
    args = worker._parser().parse_args(_args("1", "4"))
    assert (args.seed, args.horizon) == (1, 4)
