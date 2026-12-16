"""Regression: container --seed/--horizon read plain decimal digits only."""
import pytest
from alberta_framework.benchmarks import _forager_matched_container as container
def _args(op, seed, horizon):
    common = ["--contract", "x", op]
    if op == "run":
        common += ["--python", "p", "--source-root", "s", "--entrypoint", "e",
                   "--python-import-root", "i", "--config", "c",
                   "--source-inventory-sha256", "a", "--configuration-sha256", "b",
                   "--invocation-style", "v", "--result-root", "r"]
    else:
        common += ["--python", "p", "--raw-archive", "a",
                   "--raw-archive-sha256", "b", "--scorer", "s",
                   "--scorer-sha256", "c", "--result-root", "r"]
    return common + ["--seed", seed, "--horizon", horizon]
@pytest.mark.parametrize("op", ["run", "score"])
@pytest.mark.parametrize("flag", ["seed", "horizon"])
@pytest.mark.parametrize("spelling", ["+4", "1_0", " 4", "٤"])
def test_non_plain_spellings_refused(op, flag, spelling):
    seed = spelling if flag == "seed" else "1"
    horizon = spelling if flag == "horizon" else "4"
    with pytest.raises(SystemExit) as exc:
        container._parser().parse_args(_args(op, seed, horizon))
    assert exc.value.code == 2
def test_plain_spelling_still_parses():
    args = container._parser().parse_args(_args("run", "1", "4"))
    assert (args.seed, args.horizon) == (1, 4)
