"""Regression tests: --max-cells reads plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import forager_matched_campaign as lane


@pytest.mark.parametrize("spelling", ["+1", "1_0", " 1", "١"])
def test_non_plain_max_cells_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane._cli(
            ("run", "--qualification-root", "q", "--output-root", "o",
             "--max-cells", spelling)
        )
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    assert lane._plain_int("1") == 1
    assert lane._plain_int("-1") == -1
