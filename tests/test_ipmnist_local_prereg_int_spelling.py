"""Regression tests: run-shard --seed reads plain decimal digits only."""

import runpy
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DRIVER = runpy.run_path(_ROOT / ".github" / "scripts" / "ipmnist_local_prereg.py")
_PROTOCOL = sorted(_DRIVER["LOCAL_PROTOCOLS"])[0]


def _argv(seed: str) -> list[str]:
    return [
        "run-shard", "--protocol", _PROTOCOL, "--root", "r",
        "--stage", "s", "--config-name", "c", "--seed", seed,
    ]


@pytest.mark.parametrize("spelling", ["+1", "1_0", " 1", "١"])
def test_non_plain_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        _DRIVER["build_parser"]().parse_args(_argv(spelling))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = _DRIVER["build_parser"]().parse_args(_argv("12"))
    assert args.seed == 12
    assert _DRIVER["_plain_int"]("-1") == -1
