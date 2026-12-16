"""Regression tests: --shards reads plain decimal digits only."""

import runpy
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DRIVER = runpy.run_path(_ROOT / ".github" / "scripts" / "plan_pytest_shards.py")


@pytest.mark.parametrize("spelling", ["+1", "1_0", " 1", "١"])
def test_non_plain_shards_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        _DRIVER["_parser"]().parse_args(
            ["--nodeids", "n.txt", "--shards", spelling,
             "--python-version", "3.12", "--label", "x"]
        )
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = _DRIVER["_parser"]().parse_args(
        ["--nodeids", "n.txt", "--shards", "2",
         "--python-version", "3.12", "--label", "x"]
    )
    assert args.shards == 2
    assert _DRIVER["_plain_int"]("-1") == -1
