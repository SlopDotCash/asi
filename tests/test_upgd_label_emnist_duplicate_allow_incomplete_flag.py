"""The UPGD EMNIST CLI refuses a duplicate --allow-incomplete flag.

Plain ``store_true`` silently accepts the flag twice, so a duplicated
flag in a scripted merge is indistinguishable from a single one.
"""

import pytest

from alberta_framework.benchmarks.upgd_label_emnist import main

BASE = ["merge", "--plan", "plan.json", "--partials", "a.json",
        "--output", "out.json"]


def test_duplicate_allow_incomplete_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([*BASE, "--allow-incomplete", "--allow-incomplete"])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_merge_help_still_works() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["merge", "--help"])
    assert excinfo.value.code == 0
