"""The intentional-TD plan mode must not silently ignore --output."""

from __future__ import annotations

import sys

import pytest

from alberta_framework.benchmarks import intentional_td_development as campaign

pytestmark = pytest.mark.unit


def test_plan_rejects_an_output_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["intentional-td", "--plan", "--output", "result.json"]
    )
    with pytest.raises(SystemExit) as excinfo:
        campaign.main()
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--plan and --output are mutually exclusive" in captured.err


def test_plan_alone_still_prints_plan(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["intentional-td", "--plan"])
    campaign.main()
    assert capsys.readouterr().out
