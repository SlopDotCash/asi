"""Abbreviated long options must not be accepted by the BiMU campaign CLI."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import bimu_matched_campaign as campaign


def test_parser_refuses_abbreviated_long_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        campaign.main(["plan", "--root", "/tmp/root", "--roo", "/tmp/other"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --roo" in capsys.readouterr().err
