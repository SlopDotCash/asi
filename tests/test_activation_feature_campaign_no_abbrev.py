"""Abbreviated long options must not be accepted by the activation campaign CLI."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import activation_feature_campaign as campaign


def test_parser_refuses_abbreviated_long_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        campaign.main(["plan", "--stage", "cheap_screen", "--sta", "cheap_screen"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --sta" in capsys.readouterr().err
