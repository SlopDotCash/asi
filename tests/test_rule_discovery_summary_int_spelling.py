"""Regression: rule-discovery summary --seeds reads plain decimal only."""
import pytest
from alberta_framework.benchmarks import rule_discovery_summary as summary
def _argv(seeds):
    return ["--screen-dir", "s", "--confirm-dir", "c", "--seeds", *seeds]
@pytest.mark.parametrize("seeds", [["+1"], ["0_1"], [" 1"], ["١"], ["1", "+2"]])
def test_non_plain_spellings_refused(seeds):
    with pytest.raises(SystemExit) as exc:
        summary._parser().parse_args(_argv(seeds))
    assert exc.value.code == 2
def test_plain_spelling_still_parses():
    args = summary._parser().parse_args(_argv(["1", "-2"]))
    assert args.seeds == [1, -2]
