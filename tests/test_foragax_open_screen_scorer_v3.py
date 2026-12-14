from __future__ import annotations

import sys

import pytest

from alberta_framework.benchmarks import _foragax_open_screen_scorer_v3 as scorer


def test_parser_refuses_abbreviated_long_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scorer",
            "--payload-root",
            "/tmp/payload",
            "--result-root",
            "/tmp/result",
            "--horizon",
            "1",
            "--seed",
            "0",
            "--payloa",
            "/tmp",
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        scorer.main()
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --payloa" in capsys.readouterr().err
