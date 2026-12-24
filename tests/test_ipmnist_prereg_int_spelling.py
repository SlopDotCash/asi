"""Regression tests: --run-id/--run-attempt read plain decimal digits only."""

import runpy
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DRIVER = runpy.run_path(_ROOT / ".github" / "scripts" / "ipmnist_prereg.py")
_PROTOCOL = sorted(_DRIVER["PROTOCOLS"])[0]


def _argv(run_id: str, run_attempt: str) -> list[str]:
    return [
        "authorize", "--protocol", _PROTOCOL, "--repository", "r",
        "--source", "s", "--tree", "t", "--uv-lock-sha256", "u",
        "--workflow-blob-sha1", "w", "--driver-blob-sha1", "d",
        "--ref-name", "main", "--run-id", run_id,
        "--run-attempt", run_attempt, "--output", "o.json",
    ]


@pytest.mark.parametrize("spelling", ["+1", "1_0", " 1", "١"])
@pytest.mark.parametrize("field", ["run_id", "run_attempt"])
def test_non_plain_spellings_are_refused(field: str, spelling: str, capsys) -> None:
    values = {"run_id": "1", "run_attempt": "1"}
    values[field] = spelling
    with pytest.raises(SystemExit) as caught:
        _DRIVER["build_parser"]().parse_args(_argv(**values))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = _DRIVER["build_parser"]().parse_args(_argv("12", "2"))
    assert (args.run_id, args.run_attempt) == (12, 2)
    assert _DRIVER["_plain_int"]("-1") == -1
