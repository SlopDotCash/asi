"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from alberta_framework.benchmarks import new_directions_v5_v6_audit as lane

    with pytest.raises(SystemExit) as excinfo:
        lane.main(['--root', 'a', '--root', 'b'])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err
