"""Regression: sealed campaign --max-cells reads plain decimal digits only."""
import argparse
import pytest
from alberta_framework.benchmarks import (
    forager_matched_sealed_evaluation_campaign as sealed,
)
def _argv(max_cells):
    return ["run", "--qualification-root", "q", "--seal-root", "s",
            "--output-root", "o", "--trust-anchor", "a",
            "--trust-key", "k", "--trust-receipt-directory", "r",
            "--expected-trust-anchor-identity", "i",
            "--expected-seal-manifest-payload-sha256", "0" * 64,
            "--expected-open-verification-subject-sha256", "0" * 64,
            "--max-cells", max_cells]
@pytest.mark.parametrize("spelling", ["+4", "1_0", " 4", "٤"])
def test_non_plain_spellings_refused(spelling):
    with pytest.raises(SystemExit) as exc:
        sealed._cli(_argv(spelling))
    assert exc.value.code == 2
def test_plain_spelling_still_parses():
    assert sealed._plain_int("4") == 4
    with pytest.raises(argparse.ArgumentTypeError):
        sealed._plain_int("+4")
