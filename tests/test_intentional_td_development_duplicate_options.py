"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from alberta_framework.benchmarks import intentional_td_development as lane

    monkeypatch.setattr(sys, "argv", ["prog", "--output", "a", "--output", "b"])
    with pytest.raises(SystemExit) as excinfo:
        lane.main()
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err
